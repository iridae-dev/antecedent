//! Repeated-sampling coverage of the general identification functional estimator
//! (`functional.effect`) on every query, graph class, structure route and validation
//! mode it is offered under.
//!
//! One test measures one coordinate: a query, a graph class, an inference mode and a
//! structure family (a given graph, or a graph posterior). The validation modes and, for
//! a given graph, its accepted twin are sibling executions of that coordinate: the
//! driver measures each listed execution on every replicate using its own interval and scope.
//!
//! Every discrete law is an exact finite population: the enumerated contingency table
//! of a structural model whose noises are equally likely bins (the tables of the
//! `assurance/verification/conformance/estimate` known-truth fixtures). A replicate draws its rows independently
//! and uniformly from that table, so it samples the structural law itself, and the
//! population value of each identified functional is the fixture's exact truth.
//!
//! A graph posterior holds one atom: one identified atom publishes its own sampling
//! interval, whereas a mixture over atoms is a distribution over graphs.
//!
//! Point results are scored for absolute error and for coverage of their published
//! interval. A class whose structures identify different functionals publishes an
//! identified set, scored separately at its published level.
//!
//!
//! Ignored tests run via `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    reason = "test scaffolding indexes small tables and keeps one design table in one body"
)]

mod common;
#[path = "common/grid_cell.rs"]
mod grid_cell;

use antecedent::{
    AcceptedGraph, BayesianConfig, InferenceMode, PublishedScalarUncertainty, RefuteSuite, Study,
    StudyBuilder, StudyResult,
};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_discovery::adjacency_mask::{
    AdjacencyMask, adjacency_mask_from_admg, adjacency_mask_from_cpdag, adjacency_masks_from_pag,
    set_edge,
};
use antecedent_discovery::{GraphPosterior, GraphPosteriorAtomKind, SamplingSummary};
use antecedent_graph::{Admg, Cpdag, Dag, DenseNodeId, Pag, TemporalAdmg, TemporalPag};
use antecedent_prob::InferenceDiagnostics;
use common::measurement::{
    Construction, CoverageSide, CoverageTally, RecordKey, ScopeFacts, gaussian, grid_for, grid_n,
    smoke_budget, stream_seed, uniform,
};
use common::measurement_bind::constructions;
use common::reported::REPORTED_LEVEL;
use grid_cell::{
    Cell, PointTolerance, ScalarAccuracy, Target, measure_exact_fixture,
    measure_published_response_from, measure_published_scalar, run_variant, runs_by_variant,
    sharing_base,
};
use serde_json::Value;

/// Posterior draws of a Bayesian execution.
const DRAWS: usize = 400;

fn grid_rows(base: usize) -> usize {
    smoke_budget(grid_n(base), grid_for(base).n_at(0, base))
}

fn omitted_bootstrap() -> u32 {
    let full = usize::try_from(StudyBuilder::OMITTED_BOOTSTRAP).unwrap();
    u32::try_from(smoke_budget(full, 50)).unwrap()
}

/// Estimator every coordinate of this file executes, unless a design names another
/// estimator its cell lists.
const FUNCTIONAL: &str = "functional.effect";

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

// ----------------------------------------------------------------- populations

/// An exact finite population: the rows of an enumerated law, each equally likely.
#[derive(Debug, Clone)]
struct Population {
    names: Vec<String>,
    /// Column-major values, one row per population member.
    columns: Vec<Vec<f64>>,
}

impl Population {
    /// The population of `names` holding `count` copies of each `(row, count)` cell.
    fn from_cells(names: &[&str], cells: impl IntoIterator<Item = (Vec<f64>, u64)>) -> Self {
        let mut columns = vec![Vec::new(); names.len()];
        for (row, count) in cells {
            assert_eq!(row.len(), names.len(), "one value per column");
            for (column, value) in columns.iter_mut().zip(&row) {
                column.extend(std::iter::repeat_n(*value, count as usize));
            }
        }
        assert!(!columns[0].is_empty(), "an empty population");
        Self { names: names.iter().map(|name| (*name).to_owned()).collect(), columns }
    }

    /// The population of a fixture case with `columns` (names) and `contingency_table`
    /// (objects holding a value per column and a `count`).
    fn from_contingency(case: &Value) -> Self {
        Self::from_table(&case["columns"], &case["contingency_table"])
    }

    /// The population of a `columns` list and a list of cells, each an object with one
    /// value per column and a `count`.
    fn from_table(columns: &Value, table: &Value) -> Self {
        let names: Vec<&str> =
            columns.as_array().unwrap().iter().map(|name| name.as_str().unwrap()).collect();
        let cells = table.as_array().unwrap().iter().map(|cell| {
            (
                names.iter().map(|name| cell[*name].as_f64().unwrap()).collect(),
                cell["count"].as_u64().unwrap(),
            )
        });
        Self::from_cells(&names, cells)
    }

    fn size(&self) -> usize {
        self.columns[0].len()
    }

    /// Column index (the study's variable id) of `name`.
    fn index(&self, name: &str) -> u32 {
        let index = self
            .names
            .iter()
            .position(|column| column == name)
            .unwrap_or_else(|| panic!("no column {name}"));
        u32::try_from(index).unwrap()
    }

    /// `n` rows drawn independently and uniformly from the population.
    fn sample(&self, n: usize, seed: u64) -> TabularData {
        let mut u01 = uniform(seed, 0x6E1D_F00D);
        let size = self.size();
        let rows: Vec<usize> =
            (0..n).map(|_| ((u01() * size as f64) as usize).min(size - 1)).collect();
        let sampled: Vec<Vec<f64>> = self
            .columns
            .iter()
            .map(|column| rows.iter().map(|&row| column[row]).collect())
            .collect();
        TabularData::from_f64_columns(
            self.names
                .iter()
                .zip(&sampled)
                .map(|(name, values)| (name.as_str(), values.as_slice())),
        )
        .unwrap()
    }
}

// ------------------------------------------------------------------ structures

/// How an execution is given its structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Via {
    Explicit,
    Accepted,
    Posterior,
}

use Via::{Accepted, Explicit, Posterior};

/// One execution of a coordinate: its structure route and validation mode.
type Variant = (Via, RefuteSuite);

fn directed_mask(nodes: usize, edges: &[(u32, u32)]) -> AdjacencyMask {
    edges.iter().fold(AdjacencyMask::EMPTY, |mask, &(from, to)| {
        set_edge(mask, nodes, from as usize, to as usize, true)
    })
}

/// A graph posterior holding all its mass on one atom.
fn one_atom(
    nodes: usize,
    atom: AdjacencyMask,
    kind: GraphPosteriorAtomKind,
    marks: Option<AdjacencyMask>,
) -> GraphPosterior {
    let posterior = GraphPosterior::from_atoms(
        nodes,
        vec![1.0],
        vec![atom],
        vec![0.0; nodes * nodes],
        vec![0.0; nodes * nodes],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("single_atom_functional"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(kind);
    match marks {
        Some(marks) => posterior.with_mark_atoms(vec![marks]).unwrap(),
        None => posterior,
    }
}

/// The structure of a design, given as a graph or as a one-atom graph posterior.
enum Structure {
    Dag {
        nodes: u32,
        edges: Vec<(u32, u32)>,
    },
    Cpdag(Cpdag),
    Pag(Pag),
    Admg(Admg),
    /// The contemporaneous `TemporalAdmg` of a static mixed graph (every edge at lag 0);
    /// its posterior atom is the `TemporalAdmg` kind with the same packing.
    ContemporaneousAdmg(Admg),
}

impl Structure {
    fn dag(nodes: u32, edges: &[(u32, u32)]) -> Dag {
        let mut graph = Dag::with_variables(nodes);
        for &(from, to) in edges {
            graph.insert_directed(d(from), d(to)).unwrap();
        }
        graph
    }

    fn posterior(&self) -> GraphPosterior {
        match self {
            Self::Dag { nodes, edges } => {
                let nodes = *nodes as usize;
                one_atom(nodes, directed_mask(nodes, edges), GraphPosteriorAtomKind::Dag, None)
            }
            Self::Cpdag(graph) => one_atom(
                graph.node_count(),
                adjacency_mask_from_cpdag(graph).unwrap(),
                GraphPosteriorAtomKind::Cpdag,
                None,
            ),
            Self::Pag(graph) => {
                let (adjacency, marks) = adjacency_masks_from_pag(graph).unwrap();
                one_atom(graph.node_count(), adjacency, GraphPosteriorAtomKind::Pag, Some(marks))
            }
            Self::Admg(graph) => one_atom(
                graph.node_count(),
                adjacency_mask_from_admg(graph).unwrap(),
                GraphPosteriorAtomKind::Admg,
                None,
            ),
            Self::ContemporaneousAdmg(graph) => one_atom(
                graph.node_count(),
                adjacency_mask_from_admg(graph).unwrap(),
                GraphPosteriorAtomKind::TemporalAdmg,
                None,
            ),
        }
    }

    fn attach(&self, builder: StudyBuilder, via: Via) -> StudyBuilder {
        match (self, via) {
            (_, Posterior) => builder.graph_posterior(self.posterior()),
            (Self::Dag { nodes, edges }, Explicit) => builder.graph(Self::dag(*nodes, edges)),
            (Self::Dag { nodes, edges }, Accepted) => {
                builder.graph(AcceptedGraph::from(Self::dag(*nodes, edges)))
            }
            (Self::Cpdag(graph), Explicit) => builder.graph(graph.clone()),
            (Self::Cpdag(graph), Accepted) => builder.graph(AcceptedGraph::from(graph.clone())),
            (Self::Pag(graph), Explicit) => builder.graph(graph.clone()),
            (Self::Pag(graph), Accepted) => builder.graph(AcceptedGraph::from(graph.clone())),
            (Self::Admg(graph), Explicit) => builder.graph(graph.clone()),
            (Self::Admg(graph), Accepted) => builder.graph(AcceptedGraph::from(graph.clone())),
            (Self::ContemporaneousAdmg(graph), Explicit) => {
                builder.graph(TemporalAdmg::from_static_contemporaneous(graph).unwrap())
            }
            (Self::ContemporaneousAdmg(graph), Accepted) => builder.graph(AcceptedGraph::from(
                TemporalAdmg::from_static_contemporaneous(graph).unwrap(),
            )),
        }
    }
}

// ----------------------------------------------------------------------- modes

/// The inference mode of a coordinate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Frequentist,
    Bayesian,
}

impl Mode {
    fn inference(self) -> InferenceMode {
        match self {
            Self::Frequentist => InferenceMode::Frequentist,
            Self::Bayesian => {
                InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(smoke_budget(DRAWS, 40)))
            }
        }
    }

    /// `IntervalMethod::as_str()` of the scalar interval the mode reports: the normal
    /// interval from the bootstrap SE, or the quantiles of the posterior draws.
    fn interval(self) -> &'static str {
        match self {
            Self::Frequentist => "bootstrap_se",
            Self::Bayesian => "posterior_quantile",
        }
    }
}

/// The coordinate one test measures.
struct Coordinate<'a> {
    test: &'static str,
    dgp: &'static str,
    family: u64,
    estimator: &'static str,
    interval: &'static str,
    variants: &'a [Variant],
}

impl Coordinate<'_> {
    fn cell(&self) -> Cell {
        Cell {
            test: self.test,
            dgp: self.dgp,
            interval: self.interval,
            estimator: self.estimator,
            variants: self.variants.len(),
        }
    }

    fn run(
        &self,
        rep: u64,
        variant: usize,
        study: &impl Fn(u64, Variant) -> Study,
    ) -> (Study, StudyResult) {
        let seed = stream_seed(self.family, rep);
        let execution = self.variants[variant];
        let study = study(seed, execution);
        let result = run_variant(&study, &ExecutionContext::for_tests(seed))
            .unwrap_or_else(|e| panic!("{} {execution:?}: {e}", self.test));
        (study, result)
    }
}

/// Score a point-identified effect and its published interval. `unit_sd` is the design's
/// large-sample sd of `sqrt(n) * (estimate - truth)`, from the delta method on the enumerated
/// law's cell masses (the identified functional's gradient, `sum_i p_i g_i^2`), stated where
/// the design is built.
fn measure_coordinate(
    coordinate: &Coordinate<'_>,
    target: Target,
    unit_sd: f64,
    study: impl Fn(u64, Variant) -> Study + Sync,
) {
    let interval = |result: &StudyResult| {
        let published = if coordinate.interval == "posterior_quantile" {
            let posterior = result.posterior.as_ref().expect("a published effect posterior");
            let column = posterior.effect_column().expect("the posterior effect column");
            Some((posterior.summaries.q025[column], posterior.summaries.q975[column]))
        } else {
            let estimate = result.estimate().as_effect().expect("a published scalar effect");
            PublishedScalarUncertainty::select(estimate).interval(estimate)
        };
        vec![[published, None]]
    };
    measure_published_scalar(
        coordinate.cell(),
        &target,
        |rep, variant| coordinate.run(rep, variant, &study),
        interval,
        ScalarAccuracy {
            level: 0.95,
            tolerance: PointTolerance::design_se(unit_sd),
            criterion: "absolute_effect_error_within_three_design_standard_errors",
            point: StudyResult::effect,
        },
    );
}

// ------------------------------------------------------------ identified sets
//
// A class whose candidate structures identify the effect by different functionals (the ADMGs a
// PAG's MAG completion stands for, `execute_pag_path_specific`) publishes the
// enumeration-weighted mean with no standard error and no posterior, and its one interval is
// the class identified set (`structural_response.identified_set_interval`, bound as
// `identified_set`): a Frequentist execution the Imbens-Manski interval from every candidate
// refitted on shared bootstrap resamples, at 0.95 (`class_path_intervals`); a Bayesian one the
// product-posterior envelope of the candidates' Bayesian-bootstrap posteriors, at 0.90
// (`IDENTIFIED_SET_INTERVAL_LEVEL`). Each is published at that one level only, so these
// coordinates score the one published interval at its own level.
//
// Every candidate functional evaluates to the true effect on the population law (the
// generating DAG is Markov to every candidate the class admits, and the confounding a
// candidate adds touches only a root's edge into the treatment or the mediator), so the
// population identified set is the point at the truth, and the sample set's spread is
// sampling noise only. The interval is then conservative by construction (it widens to cover
// every candidate's estimate), so each record is gated one-sided: coverage at least the level,
// with no upper band (`CoverageTally::assert_one_sided`).

/// `IntervalMethod::as_str()` of a class identified-set interval.
const IDENTIFIED_SET: &str = "identified_set";

/// Level a class identified set is published at under `mode`.
fn identified_set_level(mode: Mode) -> f64 {
    match mode {
        Mode::Frequentist => 0.95,
        Mode::Bayesian => 0.9,
    }
}

/// The identified-set interval of `result`, checked to be published at `level`; `None` when
/// the candidates agreed on this sample and the result published a point.
fn identified_set(result: &StudyResult, level: f64) -> Option<(f64, f64)> {
    let set = result.structural_response.as_ref()?.identified_set_interval.as_ref()?;
    assert!((set.level - level).abs() < 1e-12, "identified set published at {}", set.level);
    Some((set.lower, set.upper))
}

/// An identified-set coordinate: the test, its generator, seed family, mode, executions and the
/// one-sided target its records state.
struct SetCoordinate<'a> {
    test: &'static str,
    dgp: &'static str,
    family: u64,
    mode: Mode,
    /// Each listed variant is evaluated on every replicate.
    variants: &'a [Variant],
    /// What the one-sided record covers.
    target: &'static str,
}

/// One execution's identified set and the runtime's binding of it.
type SetRun = (Option<(f64, f64)>, Option<(Construction, ScopeFacts, &'static str)>);

/// Measure the identified set of `coordinate` against `truth` over `n_sim()` replicates.
///
/// Every variant is scored against the same truth and seed sequence. Each tally uses the
/// interval, construction, validation and scope returned by that variant. An execution
/// whose candidates agree publishes no set and is scored as a miss.
fn measure_identified_set(
    coordinate: &SetCoordinate<'_>,
    truth: f64,
    study: impl Fn(u64, Variant) -> Study + Sync,
) {
    let level = identified_set_level(coordinate.mode);
    let test = coordinate.test;
    let execute = |rep: u64, variant: usize| -> SetRun {
        let seed = stream_seed(coordinate.family, rep);
        let execution = coordinate.variants[variant];
        let study = study(seed, execution);
        let result = run_variant(&study, &ExecutionContext::for_tests(seed))
            .unwrap_or_else(|e| panic!("{test} {execution:?}: {e}"));
        assert_eq!(
            result.logical_plan.estimator.as_deref(),
            Some(FUNCTIONAL),
            "{test} {execution:?}: estimator target"
        );
        let interval = identified_set(&result, level);
        let bound = constructions(&study.inspect().expect("inspect"), &result)
            .into_iter()
            .find(|(construction, _, _)| construction.interval_method == IDENTIFIED_SET);
        assert_eq!(
            interval.is_some(),
            bound.is_some(),
            "{test} {execution:?}: the runtime binds the identified set exactly when it is \
             published"
        );
        (interval, bound)
    };
    let tallies: Vec<CoverageTally> = runs_by_variant(coordinate.variants.len(), execute)
        .into_iter()
        .enumerate()
        .map(|(variant, runs)| {
            let key = RecordKey { test, dgp: coordinate.dgp, interval: IDENTIFIED_SET };
            let mut tally = CoverageTally::for_record(key, level);
            if variant > 0 {
                tally = tally.named(format!("{test}#v{variant}"));
            }
            for (interval, bound) in runs {
                if let Some((construction, scope, validation)) = bound {
                    tally.bind_validation(&construction, scope, validation);
                }
                tally.record(interval, truth);
            }
            tally
        })
        .collect();
    let failures: Vec<String> = tallies
        .iter()
        .filter_map(|tally| {
            std::panic::catch_unwind(|| {
                tally.assert_one_sided(CoverageSide::Lower, coordinate.target);
            })
            .err()
            .map(|e| {
                e.downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                    .unwrap_or_else(|| "coverage failure".into())
            })
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

// ---------------------------------------------------------- path-specific effect
//
// PathSpecificEffect: the effect of `t` on `y` along the paths through `a` only,
// `E[Y(A(1), B(0))] - E[Y(A(0), B(0))]` (the treatment enters `a` at the active level and
// every other child at the control level), on a supplied Dag, Admg, the contemporaneous
// projection of a TemporalAdmg, Cpdag and Pag, and on a one-atom graph posterior of each.
//
// The given-structure and Markovian posterior laws are the binary structural models of
// `assurance/verification/conformance/estimate/path_specific_mixed_graphs`: every noise is uniform on four
// equally likely bins, and the fixture's contingency table is the exact observed law
// (one row per noise cell, counts divided by their common factor). A replicate draws its
// rows uniformly from that table, so it samples the structural law itself.
//
// A graph posterior stores an atom as an adjacency mask, which cannot hold the directed and
// the bidirected edge of one pair (`adjacency_mask_from_admg` refuses a bow), so the
// fixture's latent-confounded graph (`a -> y` with `a <-> y`) has no posterior atom. The ADMG
// and TemporalAdmg posterior coordinates measure [`ps_confounded_treatment`] instead: a law
// whose latent confounder joins the treatment and the outcome, a pair no directed edge
// joins, so its graph is bow-free and still identified by the district formula.

/// Known-truth fixture of the path-specific laws on mixed graphs and classes.
fn ps_fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/path_specific_mixed_graphs/expected.json"
    ))
    .unwrap()
}

/// One path-specific design: the law, the structure of the coordinate's graph class, the
/// query and the exact population truth.
struct PsDesign {
    dgp: &'static str,
    population: Population,
    structure: Structure,
    query: antecedent_core::CausalQuery,
    truth: f64,
    /// Base sample size: at grid point 0 (`base_n / 2` rows) every positive-mass cell of
    /// the population is present with probability above `1 - 1e-6`.
    base_n: usize,
    /// The `sqrt(n)`-scale sd of the plug-in functional on this law (delta method on the
    /// cell masses), with a margin of about 20%.
    unit_sd: f64,
}

/// `district_admg` rows: 256, the rarest cells `(t=0, a=1, b=1, y=0)` and
/// `(t=1, a=0, b=0, y=1)` hold one row each (`p = 1/256`), the next rarest three. At grid
/// point 0 (`n = 4000`) a cell is missing with probability at most
/// `2 (1 - 1/256)^4000 + (1 - 3/256)^4000 ≈ 3.3e-7`.
const PS_DISTRICT_BASE_N: usize = 8_000;

/// `routed_markov` rows: 512, the rarest cell `(w=0, t=1, a=0, b=0, y=1)` holds one row
/// (`p = 1/512`), the next rarest three. At grid point 0 (`n = 7500`) a cell is missing with
/// probability at most `(1 - 1/512)^7500 + 2 (1 - 3/512)^7500 ≈ 4.3e-7`.
const PS_ROUTED_BASE_N: usize = 15_000;

/// Base sample size of [`ps_confounded_treatment`]: 512 rows, the rarest cell
/// `(t=0, a=1, b=1, y=0)` holds three (`p = 3/512`), the next rarest seven. At grid point 0
/// (`n = 2500`) some cell is missing with probability at most `Σ_cells (1 - p)^2500 ≈ 4e-7`.
const PS_CONFOUNDED_BASE_N: usize = 5_000;

/// The bow-free latent-confounded path-specific law of the ADMG and `TemporalAdmg` posterior
/// coordinates, enumerated exactly: latent `U ~ Bern(1/2)`, `T = 1[Ut < (1 + 2U)/4]`,
/// `A = 1[Ua < (1 + 2T)/4]`, `B = 1[Ub < (1 + 2T)/4]`, `Y = 1[Uy < (1 + A + B + U)/4]`, every
/// noise uniform on four bins (`U` on two). One population row per noise cell (512 rows over
/// the columns `t, a, b, y`); the graph is `t -> a, t -> b, a -> y, b -> y, t <-> y`.
///
/// `P(Y = 1 | a, b, u) = (1 + a + b + u)/4` is linear in `a` and `A(t)` does not depend on
/// `U`, so `E[Y(A(1), B(0))] - E[Y(A(0), B(0))] = E[A(1) - A(0)]/4 = (3/4 - 1/4)/4 = 0.125`.
/// The truth returned is that cross-world contrast summed over the same noise cells (exact in
/// binary floating point), checked against the closed form. The identified functional
/// `Σ_{a,b} [P(a | t=1) - P(a | t=0)] P(b | t=0) Σ_t' P(y=1 | a, b, t') P(t')` (the district
/// formula: `t` blocks the back-door `a <- t <-> y`) takes the same value on the table.
fn ps_confounded_treatment() -> (Population, f64) {
    let mut cells = Vec::with_capacity(512);
    let mut contrast = 0.0;
    for u in 0..2_usize {
        for ut in 0..4 {
            for ua in 0..4 {
                for ub in 0..4 {
                    for uy in 0..4 {
                        let a_at = |t: usize| usize::from(ua < 1 + 2 * t);
                        let b_at = |t: usize| usize::from(ub < 1 + 2 * t);
                        let y_at = |a: usize, b: usize| usize::from(uy < 1 + a + b + u);
                        let t = usize::from(ut < 1 + 2 * u);
                        let (a, b) = (a_at(t), b_at(t));
                        cells.push((vec![t as f64, a as f64, b as f64, y_at(a, b) as f64], 1));
                        contrast += y_at(a_at(1), b_at(0)) as f64 - y_at(a_at(0), b_at(0)) as f64;
                    }
                }
            }
        }
    }
    let population = Population::from_cells(&["t", "a", "b", "y"], cells);
    let truth = contrast / population.size() as f64;
    assert_eq!(truth.to_bits(), 0.125_f64.to_bits(), "the enumerated path-specific effect");
    (population, truth)
}

/// The design of graph class `class`, given (`posterior == false`) or as a one-atom graph
/// posterior.
///
/// * `district_admg` (Admg and the contemporaneous TemporalAdmg): latent `U ~ Bern(1/2)`,
///   `T ~ Bern(1/2)`, `A = 1[Ua < (1 + 2T + U)/4]`, `B = 1[Ub < (1 + 2T)/4]`,
///   `Y = 1[Uy < (1 + A + B + U)/4]`; graph `t -> a, t -> b, a -> y, b -> y, a <-> y`.
///   `P(Y = 1 | a, b, u) = (1 + a + b + u)/4` is linear in `a`, so the effect is
///   `E[A(1, U) - A(0, U)]/4 = (2/4)/4 = 0.125`. The district formula
///   `sum_b P(b | t=0) (E[Y | t=1, b] - E[Y | t=0, b])` gives the same on the table:
///   `0.75 (19/32 - 45/96) + 0.25 (81/96 - 23/32) = 0.75·0.125 + 0.25·0.125 = 0.125`.
/// * `routed_markov` (Dag, Cpdag with every edge compelled, Pag with every mark decided):
///   `W ~ Bern(1/2)`, `T = 1[Ut < (1 + 2W)/4]`, `A = 1[Ua < (1 + 2T)/4]`,
///   `B = 1[Ub < (1 + 2T)/4]`, `P(Y = 1 | a, b) = (1, 2, 2, 4)/4` for
///   `(a, b) = (0,0), (1,0), (0,1), (1,1)`; graph `w -> t, t -> a, t -> b, a -> y, b -> y`.
///   With `B(0) ~ Bern(1/4)` and `A(t) ~ Bern(p)`, `E[Y] = 0.75 (0.25 + 0.25p) +
///   0.25 (0.5 + 0.5p) = 0.3125 + 0.3125p`, so the effect is `0.3125 (3/4 - 1/4) = 0.15625`
///   (the edge g-formula `sum_{a,b} P(b | t=0) (P(a | t=1) - P(a | t=0)) E[Y | a, b]`).
///
/// The truths are read from the fixture, whose generator derives them from the structural
/// equations with exact rational arithmetic and checks the identified functional on the
/// table reproduces them.
fn ps_design(class: &str, posterior: bool) -> PsDesign {
    if posterior && matches!(class, "Admg" | "TemporalAdmg") {
        let (population, truth) = ps_confounded_treatment();
        let mut graph = Admg::with_variables(4);
        for (from, to) in [(0, 1), (0, 2), (1, 3), (2, 3)] {
            graph.insert_directed(d(from), d(to)).unwrap();
        }
        graph.insert_bidirected(d(0), d(3)).unwrap();
        return PsDesign {
            dgp: "confounded_treatment",
            population,
            structure: if class == "Admg" {
                Structure::Admg(graph)
            } else {
                Structure::ContemporaneousAdmg(graph)
            },
            query: antecedent_core::CausalQuery::PathSpecific(
                antecedent_core::PathSpecificEffectQuery::binary(v(0), v(3))
                    .with_path_nodes(vec![v(1)])
                    .with_max_len(4),
            ),
            truth,
            base_n: PS_CONFOUNDED_BASE_N,
            // Delta method on the 512-row table of `Sum_{a,b} [P(a | t=1) - P(a | t=0)] P(b | t=0)
            // Sum_t' P(y | a, b, t') P(t')`: sd .75; declared .9. Smallest grid point 2500
            // rows: tolerance `3 * .9 / 50 = .054`, truth .125.
            unit_sd: 0.9,
        };
    }
    let fixture = ps_fixture();
    let (key, base_n) = match class {
        "Admg" | "TemporalAdmg" => ("district_admg", PS_DISTRICT_BASE_N),
        "Dag" | "Cpdag" | "Pag" => ("routed_markov", PS_ROUTED_BASE_N),
        other => panic!("no path-specific design for {other}"),
    };
    let case = &fixture[key];
    let population = Population::from_contingency(case);
    let node = |name: &str| population.index(name);
    let edges = |list: &str| -> Vec<(u32, u32)> {
        case["graph"][list]
            .as_array()
            .map(|edges| {
                edges
                    .iter()
                    .map(|edge| (node(edge[0].as_str().unwrap()), node(edge[1].as_str().unwrap())))
                    .collect()
            })
            .unwrap_or_default()
    };
    let directed = edges("directed_edges");
    let nodes = u32::try_from(population.names.len()).unwrap();
    let structure = match class {
        "Dag" => Structure::Dag { nodes, edges: directed },
        "Cpdag" => {
            // The Markovian graph with every edge oriented: a class with a single completion.
            let mut graph = Cpdag::with_variables(nodes);
            for &(from, to) in &directed {
                graph.insert_directed(d(from), d(to)).unwrap();
            }
            Structure::Cpdag(graph)
        }
        "Pag" => {
            // Every mark decided: the edges out of `t` and into `y` are visible because the
            // root `w` points into `t`.
            let mut graph = Pag::with_variables(nodes);
            for &(from, to) in &directed {
                graph.insert_directed(d(from), d(to)).unwrap();
            }
            Structure::Pag(graph)
        }
        _ => {
            let mut graph = Admg::with_variables(nodes);
            for &(from, to) in &directed {
                graph.insert_directed(d(from), d(to)).unwrap();
            }
            for (left, right) in edges("bidirected_edges") {
                graph.insert_bidirected(d(left), d(right)).unwrap();
            }
            if class == "Admg" {
                Structure::Admg(graph)
            } else {
                Structure::ContemporaneousAdmg(graph)
            }
        }
    };
    let spec = &case["query"];
    let path_nodes: Vec<VariableId> = spec["path_nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| v(node(name.as_str().unwrap())))
        .collect();
    let query = antecedent_core::CausalQuery::PathSpecific(
        antecedent_core::PathSpecificEffectQuery::binary(
            v(node(spec["treatment"].as_str().unwrap())),
            v(node(spec["outcome"].as_str().unwrap())),
        )
        .with_path_nodes(path_nodes)
        .with_max_len(4),
    );
    PsDesign {
        dgp: if key == "district_admg" { "district_admg" } else { "routed_markov" },
        truth: case["truth"]["path_specific_effect"].as_f64().unwrap(),
        population,
        structure,
        query,
        base_n,
        // Delta method on the cell masses of the identified functional: `district_admg`
        // (`Sum_b P(b | t=0) (E[Y | t=1, b] - E[Y | t=0, b])`) sd 1.26, declared 1.5, smallest
        // grid point 4000 rows: tolerance `.071`, truth .125; `routed_markov` (the edge
        // g-formula `Sum_{a,b} P(b | t=0) (P(a | t=1) - P(a | t=0)) E[Y | a, b]`) sd .61,
        // declared .75, 7500 rows: tolerance `.026`, truth .15625.
        unit_sd: if key == "district_admg" { 1.5 } else { 0.75 },
    }
}

/// Given-structure variants: explicit and accepted under every validation mode.
const PS_GIVEN: [Variant; 6] = [
    (Explicit, RefuteSuite::None),
    (Accepted, RefuteSuite::None),
    (Explicit, RefuteSuite::Cheap),
    (Accepted, RefuteSuite::Cheap),
    (Explicit, RefuteSuite::Full),
    (Accepted, RefuteSuite::Full),
];

/// Given-Dag variants: the explicit Dag without validation is measured elsewhere
/// (`static_measurement.rs`), so the accepted twin without validation is the base here.
const PS_GIVEN_DAG: [Variant; 5] = [
    (Accepted, RefuteSuite::None),
    (Explicit, RefuteSuite::Cheap),
    (Accepted, RefuteSuite::Cheap),
    (Explicit, RefuteSuite::Full),
    (Accepted, RefuteSuite::Full),
];

/// Graph-posterior variants: a one-atom posterior under every validation mode.
const PS_POSTERIOR: [Variant; 3] = [
    (Posterior, RefuteSuite::None),
    (Posterior, RefuteSuite::Cheap),
    (Posterior, RefuteSuite::Full),
];

/// Measure the path-specific coordinate of `class` under `mode`.
///
/// The interval is the one the runtime binds for the result: the posterior quantiles of a
/// Bayesian execution; for a Frequentist one the normal interval from the bootstrap SE
/// (`bootstrap_se`), except on a `TemporalAdmg` structure (given, or a posterior of
/// `TemporalAdmg` atoms), whose contemporaneous-projection functional resamples circular
/// blocks of consecutive rows (`Study::functional_row_resampling` selects
/// `RowResampling::SeriesBlocks`, and `FunctionalEffect::estimate` marks the estimate with
/// the row-block family), so the runtime binds `circular_block_se` to `est ± z·se` with the
/// block-bootstrap SE.
fn ps_coverage(test: &'static str, family: u64, class: &str, mode: Mode, variants: &[Variant]) {
    let design = ps_design(class, variants[0].0 == Posterior);
    let interval = match (mode, class) {
        (Mode::Frequentist, "TemporalAdmg") => "circular_block_se",
        _ => mode.interval(),
    };
    let n = grid_rows(design.base_n);
    let design = &design;
    measure_coordinate(
        &Coordinate { test, dgp: design.dgp, family, estimator: FUNCTIONAL, interval, variants },
        Target::new(design.truth),
        design.unit_sd,
        |seed, (via, suite)| {
            let builder = Study::tabular(design.population.sample(n, seed))
                .query(design.query.clone())
                .inference(mode.inference())
                .refute(suite);
            design
                .structure
                .attach(builder, via)
                .build()
                .unwrap_or_else(|e| panic!("{test} {via:?} {suite:?}: {e}"))
        },
    );
}

#[doc = "antecedent-measurement-group 798 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/explicit/Frequentist/cheap all_observed cov.path_specific_effect.cpdag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/explicit/Frequentist/cheap all_observed.point_accuracy cov.path_specific_effect.cpdag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/accepted/Frequentist/cheap all_observed cov.path_specific_effect.cpdag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/accepted/Frequentist/cheap all_observed.point_accuracy cov.path_specific_effect.cpdag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/explicit/Frequentist/full all_observed cov.path_specific_effect.cpdag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/explicit/Frequentist/full all_observed.point_accuracy cov.path_specific_effect.cpdag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/accepted/Frequentist/full all_observed cov.path_specific_effect.cpdag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/accepted/Frequentist/full all_observed.point_accuracy cov.path_specific_effect.cpdag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/explicit/Frequentist/none all_observed cov.path_specific_effect.cpdag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/explicit/Frequentist/none all_observed.point_accuracy cov.path_specific_effect.cpdag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/accepted/Frequentist/none all_observed cov.path_specific_effect.cpdag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/accepted/Frequentist/none all_observed.point_accuracy cov.path_specific_effect.cpdag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/explicit/Frequentist/cheap all_observed cov.path_specific_effect.dag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/explicit/Frequentist/cheap all_observed.point_accuracy cov.path_specific_effect.dag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/accepted/Frequentist/cheap all_observed cov.path_specific_effect.dag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/accepted/Frequentist/cheap all_observed.point_accuracy cov.path_specific_effect.dag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/explicit/Frequentist/full all_observed cov.path_specific_effect.dag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/explicit/Frequentist/full all_observed.point_accuracy cov.path_specific_effect.dag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/accepted/Frequentist/full all_observed cov.path_specific_effect.dag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/accepted/Frequentist/full all_observed.point_accuracy cov.path_specific_effect.dag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/accepted/Frequentist/none all_observed cov.path_specific_effect.dag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/accepted/Frequentist/none all_observed.point_accuracy cov.path_specific_effect.dag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/explicit/Frequentist/cheap all_observed cov.path_specific_effect.pag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/explicit/Frequentist/cheap all_observed.point_accuracy cov.path_specific_effect.pag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/accepted/Frequentist/cheap all_observed cov.path_specific_effect.pag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/accepted/Frequentist/cheap all_observed.point_accuracy cov.path_specific_effect.pag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/explicit/Frequentist/full all_observed cov.path_specific_effect.pag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/explicit/Frequentist/full all_observed.point_accuracy cov.path_specific_effect.pag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/accepted/Frequentist/full all_observed cov.path_specific_effect.pag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/accepted/Frequentist/full all_observed.point_accuracy cov.path_specific_effect.pag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/explicit/Frequentist/none all_observed cov.path_specific_effect.pag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/explicit/Frequentist/none all_observed.point_accuracy cov.path_specific_effect.pag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/accepted/Frequentist/none all_observed cov.path_specific_effect.pag.frequentist.bootstrap_se.l95.path_specific_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/accepted/Frequentist/none all_observed.point_accuracy cov.path_specific_effect.pag.frequentist.none.l95.path_specific_dag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_dag_given_frequentist_coverage() {
    sharing_base(|| {
        {
            ps_coverage(
                "path_specific_dag_given_frequentist_coverage",
                0xFE10_0000,
                "Dag",
                Mode::Frequentist,
                &PS_GIVEN_DAG,
            );
        }
        {
            ps_coverage(
                "path_specific_dag_given_frequentist_coverage",
                0xFE10_0000,
                "Cpdag",
                Mode::Frequentist,
                &PS_GIVEN,
            );
        }
        {
            ps_coverage(
                "path_specific_dag_given_frequentist_coverage",
                0xFE10_0000,
                "Pag",
                Mode::Frequentist,
                &PS_GIVEN,
            );
        }
    });
}

#[doc = "antecedent-measurement-group 2472 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/graph_posterior/Frequentist/cheap all_observed cov.path_specific_effect.dag.frequentist.bootstrap_se.l95.path_specific_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/graph_posterior/Frequentist/cheap all_observed.point_accuracy cov.path_specific_effect.dag.frequentist.none.l95.path_specific_dag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/graph_posterior/Frequentist/full all_observed cov.path_specific_effect.dag.frequentist.bootstrap_se.l95.path_specific_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/graph_posterior/Frequentist/full all_observed.point_accuracy cov.path_specific_effect.dag.frequentist.none.l95.path_specific_dag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/graph_posterior/Frequentist/none all_observed cov.path_specific_effect.dag.frequentist.bootstrap_se.l95.path_specific_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/graph_posterior/Frequentist/none all_observed.point_accuracy cov.path_specific_effect.dag.frequentist.none.l95.path_specific_dag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_dag_graph_posterior_frequentist_coverage() {
    sharing_base(|| {
        ps_coverage(
            "path_specific_dag_graph_posterior_frequentist_coverage",
            0xFE10_0400,
            "Dag",
            Mode::Frequentist,
            &PS_POSTERIOR,
        );
    });
}

#[doc = "antecedent-measurement-group 2473 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/graph_posterior/Frequentist/cheap all_observed cov.path_specific_effect.cpdag.frequentist.bootstrap_se.l95.path_specific_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/graph_posterior/Frequentist/cheap all_observed.point_accuracy cov.path_specific_effect.cpdag.frequentist.none.l95.path_specific_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/graph_posterior/Frequentist/full all_observed cov.path_specific_effect.cpdag.frequentist.bootstrap_se.l95.path_specific_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/graph_posterior/Frequentist/full all_observed.point_accuracy cov.path_specific_effect.cpdag.frequentist.none.l95.path_specific_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/graph_posterior/Frequentist/none all_observed cov.path_specific_effect.cpdag.frequentist.bootstrap_se.l95.path_specific_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/graph_posterior/Frequentist/none all_observed.point_accuracy cov.path_specific_effect.cpdag.frequentist.none.l95.path_specific_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_cpdag_graph_posterior_frequentist_coverage() {
    sharing_base(|| {
        ps_coverage(
            "path_specific_cpdag_graph_posterior_frequentist_coverage",
            0xFE10_0401,
            "Cpdag",
            Mode::Frequentist,
            &PS_POSTERIOR,
        );
    });
}

#[doc = "antecedent-measurement-group 2474 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/graph_posterior/Frequentist/cheap all_observed cov.path_specific_effect.pag.frequentist.bootstrap_se.l95.path_specific_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/graph_posterior/Frequentist/cheap all_observed.point_accuracy cov.path_specific_effect.pag.frequentist.none.l95.path_specific_pag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/graph_posterior/Frequentist/full all_observed cov.path_specific_effect.pag.frequentist.bootstrap_se.l95.path_specific_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/graph_posterior/Frequentist/full all_observed.point_accuracy cov.path_specific_effect.pag.frequentist.none.l95.path_specific_pag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/graph_posterior/Frequentist/none all_observed cov.path_specific_effect.pag.frequentist.bootstrap_se.l95.path_specific_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/graph_posterior/Frequentist/none all_observed.point_accuracy cov.path_specific_effect.pag.frequentist.none.l95.path_specific_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_pag_graph_posterior_frequentist_coverage() {
    sharing_base(|| {
        ps_coverage(
            "path_specific_pag_graph_posterior_frequentist_coverage",
            0xFE10_0402,
            "Pag",
            Mode::Frequentist,
            &PS_POSTERIOR,
        );
    });
}

#[doc = "antecedent-measurement-group 799 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/explicit/Bayesian/cheap all_observed cov.path_specific_effect.cpdag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/explicit/Bayesian/cheap all_observed.point_accuracy cov.path_specific_effect.cpdag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/accepted/Bayesian/cheap all_observed cov.path_specific_effect.cpdag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/accepted/Bayesian/cheap all_observed.point_accuracy cov.path_specific_effect.cpdag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/explicit/Bayesian/full all_observed cov.path_specific_effect.cpdag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/explicit/Bayesian/full all_observed.point_accuracy cov.path_specific_effect.cpdag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/accepted/Bayesian/full all_observed cov.path_specific_effect.cpdag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/accepted/Bayesian/full all_observed.point_accuracy cov.path_specific_effect.cpdag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/explicit/Bayesian/none all_observed cov.path_specific_effect.cpdag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/explicit/Bayesian/none all_observed.point_accuracy cov.path_specific_effect.cpdag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/accepted/Bayesian/none all_observed cov.path_specific_effect.cpdag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/accepted/Bayesian/none all_observed.point_accuracy cov.path_specific_effect.cpdag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/explicit/Bayesian/cheap all_observed cov.path_specific_effect.dag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/explicit/Bayesian/cheap all_observed.point_accuracy cov.path_specific_effect.dag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/accepted/Bayesian/cheap all_observed cov.path_specific_effect.dag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/accepted/Bayesian/cheap all_observed.point_accuracy cov.path_specific_effect.dag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/explicit/Bayesian/full all_observed cov.path_specific_effect.dag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/explicit/Bayesian/full all_observed.point_accuracy cov.path_specific_effect.dag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/accepted/Bayesian/full all_observed cov.path_specific_effect.dag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/accepted/Bayesian/full all_observed.point_accuracy cov.path_specific_effect.dag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/accepted/Bayesian/none all_observed cov.path_specific_effect.dag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/accepted/Bayesian/none all_observed.point_accuracy cov.path_specific_effect.dag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/explicit/Bayesian/cheap all_observed cov.path_specific_effect.pag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/explicit/Bayesian/cheap all_observed.point_accuracy cov.path_specific_effect.pag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/accepted/Bayesian/cheap all_observed cov.path_specific_effect.pag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/accepted/Bayesian/cheap all_observed.point_accuracy cov.path_specific_effect.pag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/explicit/Bayesian/full all_observed cov.path_specific_effect.pag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/explicit/Bayesian/full all_observed.point_accuracy cov.path_specific_effect.pag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/accepted/Bayesian/full all_observed cov.path_specific_effect.pag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/accepted/Bayesian/full all_observed.point_accuracy cov.path_specific_effect.pag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/explicit/Bayesian/none all_observed cov.path_specific_effect.pag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/explicit/Bayesian/none all_observed.point_accuracy cov.path_specific_effect.pag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/accepted/Bayesian/none all_observed cov.path_specific_effect.pag.bayesian.posterior_quantile.l95.path_specific_dag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/accepted/Bayesian/none all_observed.point_accuracy cov.path_specific_effect.pag.bayesian.none.l95.path_specific_dag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_dag_given_bayesian_coverage() {
    sharing_base(|| {
        {
            ps_coverage(
                "path_specific_dag_given_bayesian_coverage",
                0xFE10_0001,
                "Dag",
                Mode::Bayesian,
                &PS_GIVEN_DAG,
            );
        }
        {
            ps_coverage(
                "path_specific_dag_given_bayesian_coverage",
                0xFE10_0001,
                "Cpdag",
                Mode::Bayesian,
                &PS_GIVEN,
            );
        }
        {
            ps_coverage(
                "path_specific_dag_given_bayesian_coverage",
                0xFE10_0001,
                "Pag",
                Mode::Bayesian,
                &PS_GIVEN,
            );
        }
    });
}

#[doc = "antecedent-measurement-group 2475 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/graph_posterior/Bayesian/cheap all_observed cov.path_specific_effect.dag.bayesian.posterior_quantile.l95.path_specific_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/graph_posterior/Bayesian/cheap all_observed.point_accuracy cov.path_specific_effect.dag.bayesian.none.l95.path_specific_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/graph_posterior/Bayesian/full all_observed cov.path_specific_effect.dag.bayesian.posterior_quantile.l95.path_specific_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/graph_posterior/Bayesian/full all_observed.point_accuracy cov.path_specific_effect.dag.bayesian.none.l95.path_specific_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/graph_posterior/Bayesian/none all_observed cov.path_specific_effect.dag.bayesian.posterior_quantile.l95.path_specific_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Dag/graph_posterior/Bayesian/none all_observed.point_accuracy cov.path_specific_effect.dag.bayesian.none.l95.path_specific_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_dag_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        ps_coverage(
            "path_specific_dag_graph_posterior_bayesian_coverage",
            0xFE10_0403,
            "Dag",
            Mode::Bayesian,
            &PS_POSTERIOR,
        );
    });
}

#[doc = "antecedent-measurement-group 2476 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/graph_posterior/Bayesian/cheap all_observed cov.path_specific_effect.cpdag.bayesian.posterior_quantile.l95.path_specific_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/graph_posterior/Bayesian/cheap all_observed.point_accuracy cov.path_specific_effect.cpdag.bayesian.none.l95.path_specific_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/graph_posterior/Bayesian/full all_observed cov.path_specific_effect.cpdag.bayesian.posterior_quantile.l95.path_specific_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/graph_posterior/Bayesian/full all_observed.point_accuracy cov.path_specific_effect.cpdag.bayesian.none.l95.path_specific_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/graph_posterior/Bayesian/none all_observed cov.path_specific_effect.cpdag.bayesian.posterior_quantile.l95.path_specific_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Cpdag/graph_posterior/Bayesian/none all_observed.point_accuracy cov.path_specific_effect.cpdag.bayesian.none.l95.path_specific_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_cpdag_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        ps_coverage(
            "path_specific_cpdag_graph_posterior_bayesian_coverage",
            0xFE10_0404,
            "Cpdag",
            Mode::Bayesian,
            &PS_POSTERIOR,
        );
    });
}

#[doc = "antecedent-measurement-group 2477 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/graph_posterior/Bayesian/cheap all_observed cov.path_specific_effect.pag.bayesian.posterior_quantile.l95.path_specific_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/graph_posterior/Bayesian/cheap all_observed.point_accuracy cov.path_specific_effect.pag.bayesian.none.l95.path_specific_pag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/graph_posterior/Bayesian/full all_observed cov.path_specific_effect.pag.bayesian.posterior_quantile.l95.path_specific_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/graph_posterior/Bayesian/full all_observed.point_accuracy cov.path_specific_effect.pag.bayesian.none.l95.path_specific_pag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/graph_posterior/Bayesian/none all_observed cov.path_specific_effect.pag.bayesian.posterior_quantile.l95.path_specific_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Pag/graph_posterior/Bayesian/none all_observed.point_accuracy cov.path_specific_effect.pag.bayesian.none.l95.path_specific_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_pag_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        ps_coverage(
            "path_specific_pag_graph_posterior_bayesian_coverage",
            0xFE10_0405,
            "Pag",
            Mode::Bayesian,
            &PS_POSTERIOR,
        );
    });
}

#[doc = "antecedent-measurement-group 800 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/explicit/Frequentist/cheap all_observed cov.path_specific_effect.admg.frequentist.bootstrap_se.l95.path_specific_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/explicit/Frequentist/cheap all_observed.point_accuracy cov.path_specific_effect.admg.frequentist.none.l95.path_specific_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/accepted/Frequentist/cheap all_observed cov.path_specific_effect.admg.frequentist.bootstrap_se.l95.path_specific_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/accepted/Frequentist/cheap all_observed.point_accuracy cov.path_specific_effect.admg.frequentist.none.l95.path_specific_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/explicit/Frequentist/full all_observed cov.path_specific_effect.admg.frequentist.bootstrap_se.l95.path_specific_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/explicit/Frequentist/full all_observed.point_accuracy cov.path_specific_effect.admg.frequentist.none.l95.path_specific_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/accepted/Frequentist/full all_observed cov.path_specific_effect.admg.frequentist.bootstrap_se.l95.path_specific_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/accepted/Frequentist/full all_observed.point_accuracy cov.path_specific_effect.admg.frequentist.none.l95.path_specific_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/explicit/Frequentist/none all_observed cov.path_specific_effect.admg.frequentist.bootstrap_se.l95.path_specific_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/explicit/Frequentist/none all_observed.point_accuracy cov.path_specific_effect.admg.frequentist.none.l95.path_specific_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/accepted/Frequentist/none all_observed cov.path_specific_effect.admg.frequentist.bootstrap_se.l95.path_specific_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/accepted/Frequentist/none all_observed.point_accuracy cov.path_specific_effect.admg.frequentist.none.l95.path_specific_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_admg_given_frequentist_coverage() {
    ps_coverage(
        "path_specific_admg_given_frequentist_coverage",
        0xFE10_0002,
        "Admg",
        Mode::Frequentist,
        &PS_GIVEN,
    );
}

#[doc = "antecedent-measurement-group 801 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/explicit/Bayesian/cheap all_observed cov.path_specific_effect.admg.bayesian.posterior_quantile.l95.path_specific_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/explicit/Bayesian/cheap all_observed.point_accuracy cov.path_specific_effect.admg.bayesian.none.l95.path_specific_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/accepted/Bayesian/cheap all_observed cov.path_specific_effect.admg.bayesian.posterior_quantile.l95.path_specific_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/accepted/Bayesian/cheap all_observed.point_accuracy cov.path_specific_effect.admg.bayesian.none.l95.path_specific_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/explicit/Bayesian/full all_observed cov.path_specific_effect.admg.bayesian.posterior_quantile.l95.path_specific_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/explicit/Bayesian/full all_observed.point_accuracy cov.path_specific_effect.admg.bayesian.none.l95.path_specific_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/accepted/Bayesian/full all_observed cov.path_specific_effect.admg.bayesian.posterior_quantile.l95.path_specific_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/accepted/Bayesian/full all_observed.point_accuracy cov.path_specific_effect.admg.bayesian.none.l95.path_specific_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/explicit/Bayesian/none all_observed cov.path_specific_effect.admg.bayesian.posterior_quantile.l95.path_specific_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/explicit/Bayesian/none all_observed.point_accuracy cov.path_specific_effect.admg.bayesian.none.l95.path_specific_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/accepted/Bayesian/none all_observed cov.path_specific_effect.admg.bayesian.posterior_quantile.l95.path_specific_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/accepted/Bayesian/none all_observed.point_accuracy cov.path_specific_effect.admg.bayesian.none.l95.path_specific_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_admg_given_bayesian_coverage() {
    ps_coverage(
        "path_specific_admg_given_bayesian_coverage",
        0xFE10_0003,
        "Admg",
        Mode::Bayesian,
        &PS_GIVEN,
    );
}

#[doc = "antecedent-measurement-group 802 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/explicit/Frequentist/cheap all_observed cov.path_specific_effect.temporal_admg.frequentist.circular_block_se.l95.path_specific_temporal_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/explicit/Frequentist/cheap all_observed.point_accuracy cov.path_specific_effect.temporal_admg.frequentist.none.l95.path_specific_temporal_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/accepted/Frequentist/cheap all_observed cov.path_specific_effect.temporal_admg.frequentist.circular_block_se.l95.path_specific_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/accepted/Frequentist/cheap all_observed.point_accuracy cov.path_specific_effect.temporal_admg.frequentist.none.l95.path_specific_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/explicit/Frequentist/full all_observed cov.path_specific_effect.temporal_admg.frequentist.circular_block_se.l95.path_specific_temporal_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/explicit/Frequentist/full all_observed.point_accuracy cov.path_specific_effect.temporal_admg.frequentist.none.l95.path_specific_temporal_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/accepted/Frequentist/full all_observed cov.path_specific_effect.temporal_admg.frequentist.circular_block_se.l95.path_specific_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/accepted/Frequentist/full all_observed.point_accuracy cov.path_specific_effect.temporal_admg.frequentist.none.l95.path_specific_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/explicit/Frequentist/none all_observed cov.path_specific_effect.temporal_admg.frequentist.circular_block_se.l95.path_specific_temporal_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/explicit/Frequentist/none all_observed.point_accuracy cov.path_specific_effect.temporal_admg.frequentist.none.l95.path_specific_temporal_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/accepted/Frequentist/none all_observed cov.path_specific_effect.temporal_admg.frequentist.circular_block_se.l95.path_specific_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/accepted/Frequentist/none all_observed.point_accuracy cov.path_specific_effect.temporal_admg.frequentist.none.l95.path_specific_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_temporal_admg_given_frequentist_coverage() {
    ps_coverage(
        "path_specific_temporal_admg_given_frequentist_coverage",
        0xFE10_0004,
        "TemporalAdmg",
        Mode::Frequentist,
        &PS_GIVEN,
    );
}

#[doc = "antecedent-measurement-group 803 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/explicit/Bayesian/cheap all_observed cov.path_specific_effect.temporal_admg.bayesian.posterior_quantile.l95.path_specific_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/explicit/Bayesian/cheap all_observed.point_accuracy cov.path_specific_effect.temporal_admg.bayesian.none.l95.path_specific_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/accepted/Bayesian/cheap all_observed cov.path_specific_effect.temporal_admg.bayesian.posterior_quantile.l95.path_specific_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/accepted/Bayesian/cheap all_observed.point_accuracy cov.path_specific_effect.temporal_admg.bayesian.none.l95.path_specific_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/explicit/Bayesian/full all_observed cov.path_specific_effect.temporal_admg.bayesian.posterior_quantile.l95.path_specific_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/explicit/Bayesian/full all_observed.point_accuracy cov.path_specific_effect.temporal_admg.bayesian.none.l95.path_specific_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/accepted/Bayesian/full all_observed cov.path_specific_effect.temporal_admg.bayesian.posterior_quantile.l95.path_specific_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/accepted/Bayesian/full all_observed.point_accuracy cov.path_specific_effect.temporal_admg.bayesian.none.l95.path_specific_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/explicit/Bayesian/none all_observed cov.path_specific_effect.temporal_admg.bayesian.posterior_quantile.l95.path_specific_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/explicit/Bayesian/none all_observed.point_accuracy cov.path_specific_effect.temporal_admg.bayesian.none.l95.path_specific_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/accepted/Bayesian/none all_observed cov.path_specific_effect.temporal_admg.bayesian.posterior_quantile.l95.path_specific_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/accepted/Bayesian/none all_observed.point_accuracy cov.path_specific_effect.temporal_admg.bayesian.none.l95.path_specific_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_temporal_admg_given_bayesian_coverage() {
    ps_coverage(
        "path_specific_temporal_admg_given_bayesian_coverage",
        0xFE10_0005,
        "TemporalAdmg",
        Mode::Bayesian,
        &PS_GIVEN,
    );
}

#[doc = "antecedent-measurement-group 804 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/graph_posterior/Frequentist/cheap all_observed cov.path_specific_effect.admg.frequentist.bootstrap_se.l95.path_specific_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/graph_posterior/Frequentist/cheap all_observed.point_accuracy cov.path_specific_effect.admg.frequentist.none.l95.path_specific_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/graph_posterior/Frequentist/full all_observed cov.path_specific_effect.admg.frequentist.bootstrap_se.l95.path_specific_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/graph_posterior/Frequentist/full all_observed.point_accuracy cov.path_specific_effect.admg.frequentist.none.l95.path_specific_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/graph_posterior/Frequentist/none all_observed cov.path_specific_effect.admg.frequentist.bootstrap_se.l95.path_specific_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/graph_posterior/Frequentist/none all_observed.point_accuracy cov.path_specific_effect.admg.frequentist.none.l95.path_specific_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_admg_graph_posterior_frequentist_coverage() {
    ps_coverage(
        "path_specific_admg_graph_posterior_frequentist_coverage",
        0xFE10_000C,
        "Admg",
        Mode::Frequentist,
        &PS_POSTERIOR,
    );
}

#[doc = "antecedent-measurement-group 805 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/graph_posterior/Bayesian/cheap all_observed cov.path_specific_effect.admg.bayesian.posterior_quantile.l95.path_specific_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/graph_posterior/Bayesian/cheap all_observed.point_accuracy cov.path_specific_effect.admg.bayesian.none.l95.path_specific_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/graph_posterior/Bayesian/full all_observed cov.path_specific_effect.admg.bayesian.posterior_quantile.l95.path_specific_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/graph_posterior/Bayesian/full all_observed.point_accuracy cov.path_specific_effect.admg.bayesian.none.l95.path_specific_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/graph_posterior/Bayesian/none all_observed cov.path_specific_effect.admg.bayesian.posterior_quantile.l95.path_specific_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/Admg/graph_posterior/Bayesian/none all_observed.point_accuracy cov.path_specific_effect.admg.bayesian.none.l95.path_specific_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_admg_graph_posterior_bayesian_coverage() {
    ps_coverage(
        "path_specific_admg_graph_posterior_bayesian_coverage",
        0xFE10_000D,
        "Admg",
        Mode::Bayesian,
        &PS_POSTERIOR,
    );
}

#[doc = "antecedent-measurement-group 806 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed cov.path_specific_effect.temporal_admg.frequentist.circular_block_se.l95.path_specific_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.point_accuracy cov.path_specific_effect.temporal_admg.frequentist.none.l95.path_specific_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/graph_posterior/Frequentist/full all_observed cov.path_specific_effect.temporal_admg.frequentist.circular_block_se.l95.path_specific_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/graph_posterior/Frequentist/full all_observed.point_accuracy cov.path_specific_effect.temporal_admg.frequentist.none.l95.path_specific_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/graph_posterior/Frequentist/none all_observed cov.path_specific_effect.temporal_admg.frequentist.circular_block_se.l95.path_specific_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/graph_posterior/Frequentist/none all_observed.point_accuracy cov.path_specific_effect.temporal_admg.frequentist.none.l95.path_specific_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_temporal_admg_graph_posterior_frequentist_coverage() {
    ps_coverage(
        "path_specific_temporal_admg_graph_posterior_frequentist_coverage",
        0xFE10_000E,
        "TemporalAdmg",
        Mode::Frequentist,
        &PS_POSTERIOR,
    );
}

#[doc = "antecedent-measurement-group 807 grid"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed cov.path_specific_effect.temporal_admg.bayesian.posterior_quantile.l95.path_specific_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.point_accuracy cov.path_specific_effect.temporal_admg.bayesian.none.l95.path_specific_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/graph_posterior/Bayesian/full all_observed cov.path_specific_effect.temporal_admg.bayesian.posterior_quantile.l95.path_specific_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/graph_posterior/Bayesian/full all_observed.point_accuracy cov.path_specific_effect.temporal_admg.bayesian.none.l95.path_specific_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/graph_posterior/Bayesian/none all_observed cov.path_specific_effect.temporal_admg.bayesian.posterior_quantile.l95.path_specific_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PathSpecificEffect/TemporalAdmg/graph_posterior/Bayesian/none all_observed.point_accuracy cov.path_specific_effect.temporal_admg.bayesian.none.l95.path_specific_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn path_specific_temporal_admg_graph_posterior_bayesian_coverage() {
    ps_coverage(
        "path_specific_temporal_admg_graph_posterior_bayesian_coverage",
        0xFE10_000F,
        "TemporalAdmg",
        Mode::Bayesian,
        &PS_POSTERIOR,
    );
}

// ---- MediationEffect: the natural direct effect of a mediation decomposition
//
// A mediation execution evaluates the total, natural direct and pure natural indirect
// effects on the same rows, but it publishes an interval for the requested contrast only:
// the other components are point values beside it (and, for paired draws, moments in the
// `estimate.mediation.joint` disclosure), and the calibration key names the requested
// contrast (`natural_direct.all_observed`). Each coordinate therefore requests the natural
// direct effect and scores its one reported interval.
//
// The law is the `covariate_latent` table of `assurance/verification/conformance/estimate/mediation_mixed_graphs`:
// the exact observed law of a binary structural model with a latent `U` behind `W` and `Y`,
// every noise uniform on four equally likely bins,
//
//     U = 1[Uu < 2/4]      W = 1[Uw < (1 + 2U)/4]      T = 1[Ut < (1 + 2W)/4]
//     M = 1[Um < (1 + W + T)/4]      Y = 1[Uy < (1 + min(1, T + M) + min(1, U + W))/4]
//
// so the table (512 rows, 16 cells, the smallest cell 8 rows) is the population and its
// natural direct effect `E[Y(1, M(0))] - E[Y(0, M(0))] = 5/32 = 0.15625` is the enumerated
// structural truth. `U` is independent of `T` and `M` given `W`, so every structure below
// identifies the same covariate-adjusted functional
// `sum_{w,m} P(w) P(m | T=0, w) [E(Y | 1, w, m) - E(Y | 0, w, m)]`, whose value on the table
// is that truth (`reference.py` checks the identity in exact arithmetic).

/// Base sample size of every mediation design. Grid point 0 draws `n = 1100` rows; each of
/// the 16 population cells has mass at least `8/512 = 1/64`, so the chance that any cell
/// (hence any stratum the plug-in conditions on) is empty is at most
/// `16 · (63/64)^1100 ≈ 16 · 3.0e-8 ≈ 4.9e-7`.
const MED_BASE_N: usize = 2200;

/// The enumerated natural direct effect of the `covariate_latent` law: `5/32`.
const MED_NATURAL_DIRECT: f64 = 0.156_25;

/// The generator every mediation design samples.
const MED_DGP: &str =
    "assurance/verification/conformance/estimate/mediation_mixed_graphs::covariate_latent";

/// The directed edges of the `covariate_latent` structure.
const MED_DIRECTED: [(&str, &str); 6] =
    [("w", "t"), ("w", "m"), ("w", "y"), ("t", "m"), ("t", "y"), ("m", "y")];

/// A given structure: explicit and accepted, under every validation mode.
const MED_GIVEN: &[Variant] = &[
    (Explicit, RefuteSuite::None),
    (Explicit, RefuteSuite::Cheap),
    (Explicit, RefuteSuite::Full),
    (Accepted, RefuteSuite::None),
    (Accepted, RefuteSuite::Cheap),
    (Accepted, RefuteSuite::Full),
];

/// A one-atom graph posterior, under every validation mode.
const MED_POSTERIOR: &[Variant] = &[
    (Posterior, RefuteSuite::None),
    (Posterior, RefuteSuite::Cheap),
    (Posterior, RefuteSuite::Full),
];

/// The graph class a mediation coordinate is executed on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MedClass {
    Admg,
    TemporalAdmg,
    Cpdag,
}

/// The `mediation_mixed_graphs` fixture.
fn med_fixture() -> &'static Value {
    static FIXTURE: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    FIXTURE.get_or_init(|| {
        serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/estimate/mediation_mixed_graphs/expected.json"
        ))
        .unwrap()
    })
}

/// The structure of a coordinate over the population's columns.
///
/// * A given ADMG (and the contemporaneous `TemporalAdmg` of it) is the fixture's graph: the
///   six directed edges and the latent `W <-> Y`.
/// * A graph posterior stores an atom as an adjacency mask, which cannot hold the directed
///   and the bidirected edge of one pair, so its ADMG atom is the six directed edges alone
///   (the fixture `functional_graph_posterior_mixtures` atom `covariate_adjusted`). The
///   identified functional is the same covariate adjustment, so the truth is unchanged.
/// * A CPDAG (given, or the posterior atom `adjusted`) has the six edges oriented: a class
///   with one completion, the covariate-adjusted DAG.
fn med_structure(population: &Population, class: MedClass, posterior: bool) -> Structure {
    let nodes = u32::try_from(population.names.len()).unwrap();
    let node = |name: &str| d(population.index(name));
    match class {
        MedClass::Cpdag => {
            let mut cpdag = Cpdag::with_variables(nodes);
            for (from, to) in MED_DIRECTED {
                cpdag.insert_directed(node(from), node(to)).unwrap();
            }
            Structure::Cpdag(cpdag)
        }
        MedClass::Admg | MedClass::TemporalAdmg => {
            let mut admg = Admg::with_variables(nodes);
            for (from, to) in MED_DIRECTED {
                admg.insert_directed(node(from), node(to)).unwrap();
            }
            if !posterior {
                admg.insert_bidirected(node("w"), node("y")).unwrap();
            }
            if class == MedClass::Admg {
                Structure::Admg(admg)
            } else {
                Structure::ContemporaneousAdmg(admg)
            }
        }
    }
}

/// One execution: the natural direct effect of `t` on `y` through `m` on `grid_n(base_n)` rows
/// drawn from the population, with the study's default bootstrap.
fn med_study(
    (population, base_n): (&Population, usize),
    structure: &Structure,
    mode: Mode,
    seed: u64,
    (via, suite): Variant,
) -> Study {
    let data = population.sample(grid_rows(base_n), seed);
    let query = antecedent_core::MediationQuery::binary(
        v(population.index("t")),
        v(population.index("y")),
        vec![v(population.index("m"))],
        antecedent_core::MediationContrast::NaturalDirect,
    );
    let builder = Study::tabular(data)
        .query(antecedent_core::CausalQuery::Mediation(query))
        .inference(mode.inference())
        .refute(suite);
    structure.attach(builder, via).build().unwrap()
}

/// Measure the natural direct effect's reported interval on `class` under `mode`.
///
/// The interval is the requested contrast's own: a Frequentist execution reports
/// `estimate ± z·se` from the bootstrap SE of the functional plug-in, a row bootstrap
/// (`bootstrap_se`), except on a `TemporalAdmg`, whose contemporaneous projection resamples
/// circular blocks of consecutive rows and records the row-block family
/// (`circular_block_se`, the same normal interval from that SE); a Bayesian execution reports
/// the quantiles of its Bayesian-bootstrap draws (`posterior_quantile`). A one-atom graph
/// posterior adopts its atom's uncertainty and posterior unchanged.
fn med_measure(
    test: &'static str,
    family: u64,
    class: MedClass,
    mode: Mode,
    variants: &'static [Variant],
) {
    let case = &med_fixture()["covariate_latent"];
    let truth = case["truth"]["natural_direct_effect"].as_f64().unwrap();
    assert_eq!(
        truth.to_bits(),
        MED_NATURAL_DIRECT.to_bits(),
        "the enumerated natural direct effect"
    );
    let population = Population::from_contingency(case);
    assert_eq!(population.size(), 512, "the enumerated table");
    let structure = med_structure(&population, class, variants[0].0 == Posterior);
    let interval = match (mode, class) {
        (Mode::Frequentist, MedClass::TemporalAdmg) => "circular_block_se",
        _ => mode.interval(),
    };
    measure_coordinate(
        &Coordinate { test, dgp: MED_DGP, family, estimator: FUNCTIONAL, interval, variants },
        Target::new(truth),
        // Delta method on the 16 cell masses of the covariate-adjusted functional
        // `Sum_{w,m} P(w) P(m | t=0, w) (E[Y | 1, w, m] - E[Y | 0, w, m])`: sd 1.19; declared
        // 1.4. Smallest grid point 1100 rows: tolerance `3 * 1.4 / 33.2 = .127`, truth .15625.
        1.4,
        |seed, variant| med_study((&population, MED_BASE_N), &structure, mode, seed, variant),
    );
}

#[doc = "antecedent-measurement-group 808 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/explicit/Frequentist/cheap natural_direct.all_observed cov.mediation_effect.admg.frequentist.bootstrap_se.l95.mediation_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/explicit/Frequentist/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.frequentist.none.l95.mediation_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/accepted/Frequentist/cheap natural_direct.all_observed cov.mediation_effect.admg.frequentist.bootstrap_se.l95.mediation_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/accepted/Frequentist/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.frequentist.none.l95.mediation_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/explicit/Frequentist/full natural_direct.all_observed cov.mediation_effect.admg.frequentist.bootstrap_se.l95.mediation_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/explicit/Frequentist/full natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.frequentist.none.l95.mediation_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/accepted/Frequentist/full natural_direct.all_observed cov.mediation_effect.admg.frequentist.bootstrap_se.l95.mediation_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/accepted/Frequentist/full natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.frequentist.none.l95.mediation_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/explicit/Frequentist/none natural_direct.all_observed cov.mediation_effect.admg.frequentist.bootstrap_se.l95.mediation_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/explicit/Frequentist/none natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.frequentist.none.l95.mediation_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/accepted/Frequentist/none natural_direct.all_observed cov.mediation_effect.admg.frequentist.bootstrap_se.l95.mediation_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/accepted/Frequentist/none natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.frequentist.none.l95.mediation_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_admg_given_frequentist_coverage() {
    med_measure(
        "mediation_admg_given_frequentist_coverage",
        0xFE20_0001,
        MedClass::Admg,
        Mode::Frequentist,
        MED_GIVEN,
    );
}

#[doc = "antecedent-measurement-group 809 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/explicit/Bayesian/cheap natural_direct.all_observed cov.mediation_effect.admg.bayesian.posterior_quantile.l95.mediation_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/explicit/Bayesian/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.bayesian.none.l95.mediation_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/accepted/Bayesian/cheap natural_direct.all_observed cov.mediation_effect.admg.bayesian.posterior_quantile.l95.mediation_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/accepted/Bayesian/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.bayesian.none.l95.mediation_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/explicit/Bayesian/full natural_direct.all_observed cov.mediation_effect.admg.bayesian.posterior_quantile.l95.mediation_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/explicit/Bayesian/full natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.bayesian.none.l95.mediation_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/accepted/Bayesian/full natural_direct.all_observed cov.mediation_effect.admg.bayesian.posterior_quantile.l95.mediation_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/accepted/Bayesian/full natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.bayesian.none.l95.mediation_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/explicit/Bayesian/none natural_direct.all_observed cov.mediation_effect.admg.bayesian.posterior_quantile.l95.mediation_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/explicit/Bayesian/none natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.bayesian.none.l95.mediation_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/accepted/Bayesian/none natural_direct.all_observed cov.mediation_effect.admg.bayesian.posterior_quantile.l95.mediation_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/accepted/Bayesian/none natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.bayesian.none.l95.mediation_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_admg_given_bayesian_coverage() {
    med_measure(
        "mediation_admg_given_bayesian_coverage",
        0xFE20_0002,
        MedClass::Admg,
        Mode::Bayesian,
        MED_GIVEN,
    );
}

#[doc = "antecedent-measurement-group 810 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/explicit/Frequentist/cheap natural_direct.all_observed cov.mediation_effect.temporal_admg.frequentist.circular_block_se.l95.mediation_temporal_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/explicit/Frequentist/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.frequentist.none.l95.mediation_temporal_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/accepted/Frequentist/cheap natural_direct.all_observed cov.mediation_effect.temporal_admg.frequentist.circular_block_se.l95.mediation_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/accepted/Frequentist/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.frequentist.none.l95.mediation_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/explicit/Frequentist/full natural_direct.all_observed cov.mediation_effect.temporal_admg.frequentist.circular_block_se.l95.mediation_temporal_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/explicit/Frequentist/full natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.frequentist.none.l95.mediation_temporal_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/accepted/Frequentist/full natural_direct.all_observed cov.mediation_effect.temporal_admg.frequentist.circular_block_se.l95.mediation_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/accepted/Frequentist/full natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.frequentist.none.l95.mediation_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/explicit/Frequentist/none natural_direct.all_observed cov.mediation_effect.temporal_admg.frequentist.circular_block_se.l95.mediation_temporal_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/explicit/Frequentist/none natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.frequentist.none.l95.mediation_temporal_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/accepted/Frequentist/none natural_direct.all_observed cov.mediation_effect.temporal_admg.frequentist.circular_block_se.l95.mediation_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/accepted/Frequentist/none natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.frequentist.none.l95.mediation_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_temporal_admg_given_frequentist_coverage() {
    med_measure(
        "mediation_temporal_admg_given_frequentist_coverage",
        0xFE20_0003,
        MedClass::TemporalAdmg,
        Mode::Frequentist,
        MED_GIVEN,
    );
}

#[doc = "antecedent-measurement-group 811 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/explicit/Bayesian/cheap natural_direct.all_observed cov.mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.mediation_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/explicit/Bayesian/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.bayesian.none.l95.mediation_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/accepted/Bayesian/cheap natural_direct.all_observed cov.mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.mediation_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/accepted/Bayesian/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.bayesian.none.l95.mediation_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/explicit/Bayesian/full natural_direct.all_observed cov.mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.mediation_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/explicit/Bayesian/full natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.bayesian.none.l95.mediation_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/accepted/Bayesian/full natural_direct.all_observed cov.mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.mediation_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/accepted/Bayesian/full natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.bayesian.none.l95.mediation_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/explicit/Bayesian/none natural_direct.all_observed cov.mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.mediation_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/explicit/Bayesian/none natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.bayesian.none.l95.mediation_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/accepted/Bayesian/none natural_direct.all_observed cov.mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.mediation_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/accepted/Bayesian/none natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.bayesian.none.l95.mediation_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_temporal_admg_given_bayesian_coverage() {
    med_measure(
        "mediation_temporal_admg_given_bayesian_coverage",
        0xFE20_0004,
        MedClass::TemporalAdmg,
        Mode::Bayesian,
        MED_GIVEN,
    );
}

#[doc = "antecedent-measurement-group 812 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/explicit/Frequentist/cheap natural_direct.all_observed cov.mediation_effect.cpdag.frequentist.bootstrap_se.l95.mediation_cpdag_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/explicit/Frequentist/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.frequentist.none.l95.mediation_cpdag_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/accepted/Frequentist/cheap natural_direct.all_observed cov.mediation_effect.cpdag.frequentist.bootstrap_se.l95.mediation_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/accepted/Frequentist/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.frequentist.none.l95.mediation_cpdag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/explicit/Frequentist/full natural_direct.all_observed cov.mediation_effect.cpdag.frequentist.bootstrap_se.l95.mediation_cpdag_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/explicit/Frequentist/full natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.frequentist.none.l95.mediation_cpdag_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/accepted/Frequentist/full natural_direct.all_observed cov.mediation_effect.cpdag.frequentist.bootstrap_se.l95.mediation_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/accepted/Frequentist/full natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.frequentist.none.l95.mediation_cpdag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/explicit/Frequentist/none natural_direct.all_observed cov.mediation_effect.cpdag.frequentist.bootstrap_se.l95.mediation_cpdag_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/explicit/Frequentist/none natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.frequentist.none.l95.mediation_cpdag_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/accepted/Frequentist/none natural_direct.all_observed cov.mediation_effect.cpdag.frequentist.bootstrap_se.l95.mediation_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/accepted/Frequentist/none natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.frequentist.none.l95.mediation_cpdag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_cpdag_given_frequentist_coverage() {
    sharing_base(|| {
        med_measure(
            "mediation_cpdag_given_frequentist_coverage",
            0xFE20_0005,
            MedClass::Cpdag,
            Mode::Frequentist,
            MED_GIVEN,
        );
    });
}

#[doc = "antecedent-measurement-group 2478 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/graph_posterior/Frequentist/cheap natural_direct.all_observed cov.mediation_effect.admg.frequentist.bootstrap_se.l95.mediation_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/graph_posterior/Frequentist/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.frequentist.none.l95.mediation_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/graph_posterior/Frequentist/full natural_direct.all_observed cov.mediation_effect.admg.frequentist.bootstrap_se.l95.mediation_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/graph_posterior/Frequentist/full natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.frequentist.none.l95.mediation_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/graph_posterior/Frequentist/none natural_direct.all_observed cov.mediation_effect.admg.frequentist.bootstrap_se.l95.mediation_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/graph_posterior/Frequentist/none natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.frequentist.none.l95.mediation_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_admg_graph_posterior_frequentist_coverage() {
    sharing_base(|| {
        med_measure(
            "mediation_admg_graph_posterior_frequentist_coverage",
            0xFE20_0400,
            MedClass::Admg,
            Mode::Frequentist,
            MED_POSTERIOR,
        );
    });
}

#[doc = "antecedent-measurement-group 2479 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/graph_posterior/Frequentist/cheap natural_direct.all_observed cov.mediation_effect.cpdag.frequentist.bootstrap_se.l95.mediation_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/graph_posterior/Frequentist/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.frequentist.none.l95.mediation_cpdag_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/graph_posterior/Frequentist/full natural_direct.all_observed cov.mediation_effect.cpdag.frequentist.bootstrap_se.l95.mediation_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/graph_posterior/Frequentist/full natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.frequentist.none.l95.mediation_cpdag_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/graph_posterior/Frequentist/none natural_direct.all_observed cov.mediation_effect.cpdag.frequentist.bootstrap_se.l95.mediation_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/graph_posterior/Frequentist/none natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.frequentist.none.l95.mediation_cpdag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_cpdag_graph_posterior_frequentist_coverage() {
    sharing_base(|| {
        med_measure(
            "mediation_cpdag_graph_posterior_frequentist_coverage",
            0xFE20_0401,
            MedClass::Cpdag,
            Mode::Frequentist,
            MED_POSTERIOR,
        );
    });
}

#[doc = "antecedent-measurement-group 813 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/explicit/Bayesian/cheap natural_direct.all_observed cov.mediation_effect.cpdag.bayesian.posterior_quantile.l95.mediation_cpdag_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/explicit/Bayesian/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.bayesian.none.l95.mediation_cpdag_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/accepted/Bayesian/cheap natural_direct.all_observed cov.mediation_effect.cpdag.bayesian.posterior_quantile.l95.mediation_cpdag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/accepted/Bayesian/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.bayesian.none.l95.mediation_cpdag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/explicit/Bayesian/full natural_direct.all_observed cov.mediation_effect.cpdag.bayesian.posterior_quantile.l95.mediation_cpdag_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/explicit/Bayesian/full natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.bayesian.none.l95.mediation_cpdag_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/accepted/Bayesian/full natural_direct.all_observed cov.mediation_effect.cpdag.bayesian.posterior_quantile.l95.mediation_cpdag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/accepted/Bayesian/full natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.bayesian.none.l95.mediation_cpdag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/explicit/Bayesian/none natural_direct.all_observed cov.mediation_effect.cpdag.bayesian.posterior_quantile.l95.mediation_cpdag_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/explicit/Bayesian/none natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.bayesian.none.l95.mediation_cpdag_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/accepted/Bayesian/none natural_direct.all_observed cov.mediation_effect.cpdag.bayesian.posterior_quantile.l95.mediation_cpdag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/accepted/Bayesian/none natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.bayesian.none.l95.mediation_cpdag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_cpdag_given_bayesian_coverage() {
    sharing_base(|| {
        med_measure(
            "mediation_cpdag_given_bayesian_coverage",
            0xFE20_0006,
            MedClass::Cpdag,
            Mode::Bayesian,
            MED_GIVEN,
        );
    });
}

#[doc = "antecedent-measurement-group 2480 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/graph_posterior/Bayesian/cheap natural_direct.all_observed cov.mediation_effect.admg.bayesian.posterior_quantile.l95.mediation_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/graph_posterior/Bayesian/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.bayesian.none.l95.mediation_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/graph_posterior/Bayesian/full natural_direct.all_observed cov.mediation_effect.admg.bayesian.posterior_quantile.l95.mediation_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/graph_posterior/Bayesian/full natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.bayesian.none.l95.mediation_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/graph_posterior/Bayesian/none natural_direct.all_observed cov.mediation_effect.admg.bayesian.posterior_quantile.l95.mediation_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Admg/graph_posterior/Bayesian/none natural_direct.all_observed.point_accuracy cov.mediation_effect.admg.bayesian.none.l95.mediation_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_admg_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        med_measure(
            "mediation_admg_graph_posterior_bayesian_coverage",
            0xFE20_0402,
            MedClass::Admg,
            Mode::Bayesian,
            MED_POSTERIOR,
        );
    });
}

#[doc = "antecedent-measurement-group 2481 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/graph_posterior/Bayesian/cheap natural_direct.all_observed cov.mediation_effect.cpdag.bayesian.posterior_quantile.l95.mediation_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/graph_posterior/Bayesian/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.bayesian.none.l95.mediation_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/graph_posterior/Bayesian/full natural_direct.all_observed cov.mediation_effect.cpdag.bayesian.posterior_quantile.l95.mediation_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/graph_posterior/Bayesian/full natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.bayesian.none.l95.mediation_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/graph_posterior/Bayesian/none natural_direct.all_observed cov.mediation_effect.cpdag.bayesian.posterior_quantile.l95.mediation_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Cpdag/graph_posterior/Bayesian/none natural_direct.all_observed.point_accuracy cov.mediation_effect.cpdag.bayesian.none.l95.mediation_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_cpdag_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        med_measure(
            "mediation_cpdag_graph_posterior_bayesian_coverage",
            0xFE20_0403,
            MedClass::Cpdag,
            Mode::Bayesian,
            MED_POSTERIOR,
        );
    });
}

#[doc = "antecedent-measurement-group 814 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/graph_posterior/Frequentist/cheap natural_direct.all_observed cov.mediation_effect.temporal_admg.frequentist.circular_block_se.l95.mediation_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/graph_posterior/Frequentist/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.frequentist.none.l95.mediation_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/graph_posterior/Frequentist/full natural_direct.all_observed cov.mediation_effect.temporal_admg.frequentist.circular_block_se.l95.mediation_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/graph_posterior/Frequentist/full natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.frequentist.none.l95.mediation_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/graph_posterior/Frequentist/none natural_direct.all_observed cov.mediation_effect.temporal_admg.frequentist.circular_block_se.l95.mediation_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/graph_posterior/Frequentist/none natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.frequentist.none.l95.mediation_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_temporal_admg_graph_posterior_frequentist_coverage() {
    med_measure(
        "mediation_temporal_admg_graph_posterior_frequentist_coverage",
        0xFE20_0009,
        MedClass::TemporalAdmg,
        Mode::Frequentist,
        MED_POSTERIOR,
    );
}

#[doc = "antecedent-measurement-group 815 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/graph_posterior/Bayesian/cheap natural_direct.all_observed cov.mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.mediation_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/graph_posterior/Bayesian/cheap natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.bayesian.none.l95.mediation_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/graph_posterior/Bayesian/full natural_direct.all_observed cov.mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.mediation_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/graph_posterior/Bayesian/full natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.bayesian.none.l95.mediation_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/graph_posterior/Bayesian/none natural_direct.all_observed cov.mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.mediation_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/TemporalAdmg/graph_posterior/Bayesian/none natural_direct.all_observed.point_accuracy cov.mediation_effect.temporal_admg.bayesian.none.l95.mediation_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_temporal_admg_graph_posterior_bayesian_coverage() {
    med_measure(
        "mediation_temporal_admg_graph_posterior_bayesian_coverage",
        0xFE20_000A,
        MedClass::TemporalAdmg,
        Mode::Bayesian,
        MED_POSTERIOR,
    );
}

/// Base sample size of the `markov_parents` PAG design: 256 rows, the rarest cell holds one
/// (`p = 1/256`), the next rarest two. At grid point 0 (`n = 4000`) some cell is missing with
/// probability at most `Σ_cells (1 - p)^4000 ≈ 1.7e-7`.
const MED_PAG_BASE_N: usize = 8_000;

/// The natural direct effect of the `markov_parents` law (`c -> t`, `w -> m`, `t -> m`,
/// `t -> y`, `m -> y`, a DAG over the observed columns `c, w, t, m, y`) on its PAG, every
/// edge directed. The edges out of the roots `c` and `w` are invisible, so the PAG's MAG
/// completion stands for ADMGs that add `c <-> t` or `w <-> m`; their functionals differ as
/// expressions (`execute_pag_path_specific`) and the execution publishes the class identified
/// set. Neither added edge touches `m -> y` or the treatment's effect on `m` and `y`, so every
/// candidate's functional takes the enumerated natural direct effect `5/32` on the table.
fn med_pag_identified_set(test: &'static str, family: u64, mode: Mode) {
    let case = &med_fixture()["markov_parents"];
    let truth = case["truth"]["natural_direct_effect"].as_f64().unwrap();
    assert_eq!(truth.to_bits(), 0.156_25_f64.to_bits(), "the enumerated natural direct effect");
    let population = Population::from_contingency(case);
    assert_eq!(population.size(), 256, "the enumerated table");
    let nodes = u32::try_from(population.names.len()).unwrap();
    let mut pag = Pag::with_variables(nodes);
    for edge in case["graph"]["directed_edges"].as_array().unwrap() {
        let node = |at: usize| d(population.index(edge[at].as_str().unwrap()));
        pag.insert_directed(node(0), node(1)).unwrap();
    }
    let structure = Structure::Pag(pag);
    measure_identified_set(
        &SetCoordinate {
            test,
            dgp: "assurance/verification/conformance/estimate/mediation_mixed_graphs::markov_parents",
            family,
            mode,
            variants: MED_GIVEN,
            target: "the population identified set, the point at the natural direct effect \
                     every candidate functional takes on the table",
        },
        truth,
        |seed, variant| med_study((&population, MED_PAG_BASE_N), &structure, mode, seed, variant),
    );
}

#[doc = "antecedent-measurement-group 816 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Pag/explicit/Frequentist/cheap natural_direct.all_observed cov.mediation_effect.pag.frequentist.identified_set.l95.mediation_pag_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Pag/accepted/Frequentist/cheap natural_direct.all_observed cov.mediation_effect.pag.frequentist.identified_set.l95.mediation_pag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Pag/explicit/Frequentist/full natural_direct.all_observed cov.mediation_effect.pag.frequentist.identified_set.l95.mediation_pag_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Pag/accepted/Frequentist/full natural_direct.all_observed cov.mediation_effect.pag.frequentist.identified_set.l95.mediation_pag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Pag/explicit/Frequentist/none natural_direct.all_observed cov.mediation_effect.pag.frequentist.identified_set.l95.mediation_pag_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Pag/accepted/Frequentist/none natural_direct.all_observed cov.mediation_effect.pag.frequentist.identified_set.l95.mediation_pag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_pag_given_frequentist_coverage() {
    med_pag_identified_set(
        "mediation_pag_given_frequentist_coverage",
        0xFE20_000D,
        Mode::Frequentist,
    );
}

#[doc = "antecedent-measurement-group 817 grid"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Pag/explicit/Bayesian/cheap natural_direct.all_observed cov.mediation_effect.pag.bayesian.identified_set.l90.mediation_pag_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Pag/accepted/Bayesian/cheap natural_direct.all_observed cov.mediation_effect.pag.bayesian.identified_set.l90.mediation_pag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Pag/explicit/Bayesian/full natural_direct.all_observed cov.mediation_effect.pag.bayesian.identified_set.l90.mediation_pag_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Pag/accepted/Bayesian/full natural_direct.all_observed cov.mediation_effect.pag.bayesian.identified_set.l90.mediation_pag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Pag/explicit/Bayesian/none natural_direct.all_observed cov.mediation_effect.pag.bayesian.identified_set.l90.mediation_pag_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:MediationEffect/Pag/accepted/Bayesian/none natural_direct.all_observed cov.mediation_effect.pag.bayesian.identified_set.l90.mediation_pag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn mediation_pag_given_bayesian_coverage() {
    med_pag_identified_set("mediation_pag_given_bayesian_coverage", 0xFE20_000E, Mode::Bayesian);
}

// ---- cross-world effects: the counterfactual and the natural direct effect
//
// A counterfactual (the effect on the treated, `E[Y_{x=1} | X = 0] - E[Y | X = 0]`) on a
// latent-confounded class (ADMG, contemporaneous temporal ADMG, PAG) is identified by ID* and
// evaluated on the empirical cell table; a natural direct effect on an ADMG, a temporal ADMG,
// a CPDAG, a PAG or a DAG posterior atom is the path-specific functional along the edges
// that avoid the mediator, evaluated by the finite-discrete plug-in. Both routes publish a
// row-resampled interval: a Frequentist execution the normal interval from the 199-replicate
// row bootstrap SE of the identified functional, a Bayesian one the equal-tailed quantiles of
// the Dirichlet row-weight (Bayesian-bootstrap) posterior of the functional. A Frequentist
// counterfactual resamples only when a replicate count is requested
// (`omitted_bootstrap_resamples` leaves an omitted count at zero, and the route then publishes
// the point with no standard error), so a Frequentist execution requests the default count,
// [`StudyBuilder::OMITTED_BOOTSTRAP`].
//
// Every law is a count table of `assurance/verification/conformance/estimate/cross_world_class_truth` (the
// counterfactual graph-posterior coordinates read the same tables from
// `assurance/verification/conformance/estimate/cross_world_counterfactual_posterior`). The table is the population,
// a replicate draws its rows uniformly from it, and the fixture's value is the identified
// functional evaluated on the table's own cell counts (in exact rational arithmetic by the
// fixture's `reference.py`), so it is the population value of the reported functional.

/// Base sample size of the 8-cell `front_door` table: its smallest cell has probability
/// `48/2000 = 0.024`, so at the grid's first point (`n = 700`) the chance that any of the 8
/// cells is absent is `8 * 0.976^700 < 1e-6`.
const CW_FRONT_DOOR_N: usize = 1400;

/// Base sample size of the 16- and 32-cell tables (`side_path_chain`, `two_mediators`,
/// `mediated_two_parents`): their smallest cells have probability `8/3200 = 0.0025` and
/// `6/2500 = 0.0024`, so at the grid's first point (`n = 7000`) the chance that any cell is
/// absent is at most `32 * 0.9976^7000 < 1e-6`.
const CW_WIDE_N: usize = 14_000;

/// The cross-world class fixture: the count tables and each case's exact functional.
fn cw_class_pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/cross_world_class_truth/expected.json"
    ))
    .unwrap()
}

/// The counterfactual graph-posterior fixture: the same `front_door` and `side_path_chain`
/// tables and their effects on the treated.
fn cw_posterior_pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/cross_world_counterfactual_posterior/expected.json"
    ))
    .unwrap()
}

/// The population of the fixture table `name`: `columns` and a list of cells, each with its
/// `levels` (one per column) and its `count`.
fn cw_population(pin: &Value, name: &str) -> Population {
    let spec = &pin["tables"][name];
    let names: Vec<&str> =
        spec["columns"].as_array().unwrap().iter().map(|c| c.as_str().unwrap()).collect();
    let cells = spec["counts"].as_array().unwrap().iter().map(|cell| {
        let levels: Vec<f64> =
            cell["levels"].as_array().unwrap().iter().map(|l| l.as_f64().unwrap()).collect();
        (levels, cell["count"].as_u64().unwrap())
    });
    Population::from_cells(&names, cells)
}

/// The exact value of fixture case `case`.
fn cw_truth(pin: &Value, case: &str) -> f64 {
    pin["cases"][case]["expected"].as_f64().unwrap()
}

/// The effect on the treated of setting `treatment` to 1 on `outcome`.
fn cw_counterfactual(treatment: u32, outcome: u32) -> antecedent_core::CausalQuery {
    antecedent_core::CausalQuery::Counterfactual(antecedent_core::CounterfactualQuery::new(
        v(outcome),
        vec![antecedent_core::Intervention::set(v(treatment), antecedent_core::Value::f64(1.0))],
    ))
}

/// The natural direct effect of `treatment` on `outcome` avoiding `mediator`.
fn cw_nested(treatment: u32, mediator: u32, outcome: u32) -> antecedent_core::CausalQuery {
    antecedent_core::CausalQuery::NestedCounterfactual(
        antecedent_core::NestedCounterfactualQuery::new(v(treatment), v(mediator), v(outcome))
            .unwrap(),
    )
}

fn cw_admg(nodes: u32, directed: &[(u32, u32)], bidirected: &[(u32, u32)]) -> Admg {
    let mut graph = Admg::with_variables(nodes);
    for &(from, to) in directed {
        graph.insert_directed(d(from), d(to)).unwrap();
    }
    for &(a, b) in bidirected {
        graph.insert_bidirected(d(a), d(b)).unwrap();
    }
    graph
}

fn cw_pag(nodes: u32, directed: &[(u32, u32)]) -> Pag {
    let mut graph = Pag::with_variables(nodes);
    for &(from, to) in directed {
        graph.insert_directed(d(from), d(to)).unwrap();
    }
    graph
}

fn cw_cpdag(nodes: u32, directed: &[(u32, u32)]) -> Cpdag {
    let mut graph = Cpdag::with_variables(nodes);
    for &(from, to) in directed {
        graph.insert_directed(d(from), d(to)).unwrap();
    }
    graph
}

/// `t -> m -> y` with `t <-> y` over the `front_door` columns `t, m, y`.
fn cw_front_door_admg() -> Admg {
    cw_admg(3, &[(0, 1), (1, 2)], &[(0, 2)])
}

/// `t -> m`, `t -> y`, `m -> y` with no latent edge over the `front_door` columns.
fn cw_mediator_admg() -> Admg {
    cw_admg(3, &[(0, 1), (0, 2), (1, 2)], &[])
}

/// `w -> x`, `w -> z`, `z -> y`, `x -> y` over the `side_path_chain` columns `w, x, z, y`.
fn cw_side_path_pag() -> Pag {
    cw_pag(4, &[(0, 1), (0, 2), (2, 3), (1, 3)])
}

/// `c -> t`, `w -> m`, `t -> m`, `t -> y`, `m -> y` over the `mediated_two_parents` columns
/// `c, w, t, m, y`.
fn cw_mediated_pag() -> Pag {
    cw_pag(5, &[(0, 2), (1, 3), (2, 3), (2, 4), (3, 4)])
}

/// `t -> a`, `t -> b`, `a -> y`, `b -> y` over the `two_mediators` columns `t, a, b, y`.
fn cw_two_mediators_cpdag() -> Cpdag {
    cw_cpdag(4, &[(0, 1), (0, 2), (1, 3), (2, 3)])
}

/// One cross-world law: the population, the query, the structure and the exact truth.
struct CwDesign {
    population: Population,
    query: antecedent_core::CausalQuery,
    structure: Structure,
    truth: f64,
    base_n: usize,
    /// The `sqrt(n)`-scale sd of the plug-in on the table (delta method on the cell masses),
    /// with a margin of about 20%.
    unit_sd: f64,
}

/// The effect on the treated of the `front_door` table on the front-door structure:
/// `sum_m P(m | t=1) P(y=1 | m, t=0) - P(y=1 | t=0) = (0.2 * 0.1 + 0.8 * 0.6) - 0.2 = 0.3`
/// (`P(m=1 | t=1) = 480/600`, `P(y=1 | m=0, t=0) = 112/1120`, `P(y=1 | m=1, t=0) = 168/280`,
/// `P(y=1 | t=0) = 280/1400`). `structure` wraps [`cw_front_door_admg`].
fn cw_front_door_counterfactual(pin: &Value, structure: Structure) -> CwDesign {
    CwDesign {
        population: cw_population(pin, "front_door"),
        query: cw_counterfactual(0, 2),
        structure,
        truth: cw_truth(pin, "admg_counterfactual"),
        base_n: CW_FRONT_DOOR_N,
        // Delta method on the 8 cell masses: sd .93, declared 1.15; smallest grid point 700
        // rows: tolerance `3 * 1.15 / 26.5 = .13`, truth .3.
        unit_sd: 1.15,
    }
}

/// The effect on the treated of `x` on `y` in the `side_path_chain` table on its PAG (the
/// edge `x -> y` is visible and `z` is the outcome's one other parent, not a descendant of
/// `x`): `sum_z P(z | x=0) P(y=1 | x=1, z) - P(y=1 | x=0) = (0.65 * 0.4 + 0.35 * 0.8) - 0.24
/// = 0.3`.
fn cw_side_path_counterfactual(pin: &Value, structure: Structure) -> CwDesign {
    CwDesign {
        population: cw_population(pin, "side_path_chain"),
        query: cw_counterfactual(1, 3),
        structure,
        truth: cw_truth(pin, "pag_counterfactual"),
        base_n: CW_WIDE_N,
        // Delta method on the 16 cell masses: sd .97, declared 1.2; smallest grid point 7000
        // rows: tolerance `3 * 1.2 / 83.7 = .043`, truth .3.
        unit_sd: 1.2,
    }
}

/// The natural direct effect of `t` on `y` avoiding `m` in the `front_door` table on the
/// latent-free mediator structure, by the mediation formula:
/// `sum_m P(m | t=0) [P(y=1 | t=1, m) - P(y=1 | t=0, m)] = 0.8 (0.5 - 0.1) + 0.2 (0.9 - 0.6)
/// = 0.38`.
fn cw_front_door_direct(pin: &Value, structure: Structure) -> CwDesign {
    CwDesign {
        population: cw_population(pin, "front_door"),
        query: cw_nested(0, 1, 2),
        structure,
        truth: cw_truth(pin, "admg_natural_direct"),
        base_n: CW_FRONT_DOOR_N,
        // Delta method on the 8 cell masses: sd 1.69, declared 2.0; smallest grid point 700
        // rows: tolerance `3 * 2 / 26.5 = .23`, truth .38.
        unit_sd: 2.0,
    }
}

/// The natural direct effect of `t` on `y` avoiding `m` in the `mediated_two_parents` table
/// on its all-visible PAG: `0.8 (0.5 - 0.1) + 0.2 (0.9 - 0.6) = 0.38`.
fn cw_mediated_direct(pin: &Value, structure: Structure) -> CwDesign {
    CwDesign {
        population: cw_population(pin, "mediated_two_parents"),
        query: cw_nested(2, 3, 4),
        structure,
        truth: cw_truth(pin, "pag_natural_direct"),
        base_n: CW_WIDE_N,
        // Delta method on the 32 cell masses (the mediator's parent `w` stratified or not):
        // sd 1.15 to 1.17, declared 1.4; smallest grid point 7000 rows: tolerance
        // `3 * 1.4 / 83.7 = .050`, truth .38.
        unit_sd: 1.4,
    }
}

/// The natural direct effect of `t` on `y` avoiding the mediator `a` in the `two_mediators`
/// table (the effect along `t -> b -> y`), by the edge g-formula:
/// `sum_a P(a | t=0) sum_b [P(b | t=1) - P(b | t=0)] P(y=1 | a, b)
/// = 0.8 * 0.4 (0.25 - 0.05) + 0.2 * 0.4 (0.8 - 0.4) = 0.096`.
fn cw_two_mediators_direct(pin: &Value, structure: Structure) -> CwDesign {
    CwDesign {
        population: cw_population(pin, "two_mediators"),
        query: cw_nested(0, 1, 3),
        structure,
        truth: cw_truth(pin, "cpdag_path_specific"),
        base_n: CW_WIDE_N,
        // Delta method on the 16 cell masses of the edge g-formula: sd .39, declared .5;
        // smallest grid point 7000 rows: tolerance `3 * .5 / 83.7 = .018`, truth .096.
        unit_sd: 0.5,
    }
}

/// Measure `design` as the coordinate `test` with the interval `mode` reports: the
/// bootstrap-SE normal interval of a Frequentist execution, the posterior effect column of a
/// Bayesian one (the population counterfactual's `counterfactual_effect` draws, the
/// functional plug-in's effect draws).
fn cw_measure(
    test: &'static str,
    dgp: &'static str,
    family: u64,
    mode: Mode,
    variants: &[Variant],
    design: &CwDesign,
) {
    measure_coordinate(
        &Coordinate {
            test,
            dgp,
            family,
            estimator: FUNCTIONAL,
            interval: mode.interval(),
            variants,
        },
        Target {
            label: matches!(design.query, antecedent_core::CausalQuery::Counterfactual(_))
                .then(|| "published".to_owned()),
            ..Target::new(design.truth)
        },
        design.unit_sd,
        |seed, variant| cw_study(test, design, mode, seed, variant),
    );
}

/// Score the frequentist point these cells publish. The support row lists
/// `interval = ["none"]`: a bootstrap request is a different procedure, so the
/// study asks for no replicates and the record is the point, not a coverage interval.
fn cw_point(
    test: &'static str,
    dgp: &'static str,
    family: u64,
    variants: &[Variant],
    design: &CwDesign,
) {
    measure_published_scalar(
        Cell { test, dgp, interval: "none", estimator: FUNCTIONAL, variants: variants.len() },
        &Target::new(design.truth),
        |rep, variant| {
            let seed = stream_seed(family, rep);
            let execution = variants[variant];
            let study = cw_point_study(test, design, seed, execution);
            let result = run_variant(&study, &ExecutionContext::for_tests(seed))
                .unwrap_or_else(|e| panic!("{test} {execution:?}: {e}"));
            (study, result)
        },
        |_| vec![[None, None]],
        ScalarAccuracy {
            level: 0.95,
            tolerance: PointTolerance::design_se(design.unit_sd),
            criterion: "absolute_effect_error_within_three_design_standard_errors",
            point: StudyResult::effect,
        },
    );
}

/// Compare a frequentist `gcm.fit` point on one fixed table with its expected value. The table
/// is the same at every replicate, so this is one exact comparison per variant (the group runs
/// `once`), not a success rate; `tolerance` is the fixture's numerical agreement. These cells
/// publish no sampling interval.
fn gcm_point(
    test: &'static str,
    dgp: &'static str,
    family: u64,
    expected: f64,
    tolerance: f64,
    criterion: &'static str,
    variants: &[Variant],
    study: impl Fn(Variant) -> Study + Sync,
) {
    measure_exact_fixture(
        Cell { test, dgp, interval: "none", estimator: "gcm.fit", variants: variants.len() },
        expected,
        tolerance,
        criterion,
        |variant| {
            let execution = variants[variant];
            let study = study(execution);
            let result = run_variant(&study, &ExecutionContext::for_tests(stream_seed(family, 0)))
                .unwrap_or_else(|e| panic!("{test} {execution:?}: {e}"));
            (study, result)
        },
        StudyResult::effect,
    );
}

/// One frequentist execution of `design` with no bootstrap replicates.
fn cw_point_study(test: &str, design: &CwDesign, seed: u64, (via, suite): Variant) -> Study {
    let n = grid_rows(design.base_n);
    design
        .structure
        .attach(
            Study::tabular(design.population.sample(n, seed))
                .query(design.query.clone())
                .inference(InferenceMode::Frequentist)
                .refute(suite)
                .bootstrap_replicates(0),
            via,
        )
        .build()
        .unwrap_or_else(|e| panic!("{test} {via:?} {suite:?}: {e}"))
}

/// One execution of `design` on `grid_n(design.base_n)` rows drawn with `seed`.
fn cw_study(test: &str, design: &CwDesign, mode: Mode, seed: u64, (via, suite): Variant) -> Study {
    let n = grid_rows(design.base_n);
    let builder = Study::tabular(design.population.sample(n, seed))
        .query(design.query.clone())
        .inference(mode.inference())
        .refute(suite);
    let builder = match mode {
        Mode::Frequentist => builder.bootstrap_replicates(omitted_bootstrap()),
        Mode::Bayesian => builder,
    };
    design
        .structure
        .attach(builder, via)
        .build()
        .unwrap_or_else(|e| panic!("{test} {via:?} {suite:?}: {e}"))
}

/// Every validation mode of a graph posterior.
const CW_POSTERIOR_ALL: [Variant; 3] = [
    (Posterior, RefuteSuite::None),
    (Posterior, RefuteSuite::Cheap),
    (Posterior, RefuteSuite::Full),
];

/// Every validation mode of a given graph, explicit and accepted.
const CW_GIVEN_ALL: [Variant; 6] = [
    (Explicit, RefuteSuite::None),
    (Accepted, RefuteSuite::None),
    (Explicit, RefuteSuite::Cheap),
    (Accepted, RefuteSuite::Cheap),
    (Explicit, RefuteSuite::Full),
    (Accepted, RefuteSuite::Full),
];

#[doc = "antecedent-measurement-group 818 grid"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/graph_posterior/Frequentist/cheap counterfactual.mean_ite cov.counterfactual.admg.frequentist.bootstrap_se.l95.counterfactual_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/graph_posterior/Frequentist/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.frequentist.none.l95.counterfactual_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/graph_posterior/Frequentist/full counterfactual.mean_ite cov.counterfactual.admg.frequentist.bootstrap_se.l95.counterfactual_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/graph_posterior/Frequentist/full counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.frequentist.none.l95.counterfactual_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/graph_posterior/Frequentist/none counterfactual.mean_ite cov.counterfactual.admg.frequentist.bootstrap_se.l95.counterfactual_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/graph_posterior/Frequentist/none counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.frequentist.none.l95.counterfactual_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/graph_posterior/Frequentist/cheap counterfactual.mean_ite cov.counterfactual.temporal_admg.frequentist.bootstrap_se.l95.counterfactual_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/graph_posterior/Frequentist/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.frequentist.none.l95.counterfactual_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/graph_posterior/Frequentist/full counterfactual.mean_ite cov.counterfactual.temporal_admg.frequentist.bootstrap_se.l95.counterfactual_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/graph_posterior/Frequentist/full counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.frequentist.none.l95.counterfactual_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/graph_posterior/Frequentist/none counterfactual.mean_ite cov.counterfactual.temporal_admg.frequentist.bootstrap_se.l95.counterfactual_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/graph_posterior/Frequentist/none counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.frequentist.none.l95.counterfactual_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_admg_graph_posterior_frequentist_coverage() {
    sharing_base(|| {
        {
            let pin = cw_posterior_pin();
            cw_measure(
                "counterfactual_admg_graph_posterior_frequentist_coverage",
                "cross_world_front_door_admg_atom",
                0xFE30_0000,
                Mode::Frequentist,
                &CW_POSTERIOR_ALL,
                &cw_front_door_counterfactual(&pin, Structure::Admg(cw_front_door_admg())),
            );
        }
        {
            let pin = cw_posterior_pin();
            cw_measure(
                "counterfactual_admg_graph_posterior_frequentist_coverage",
                "cross_world_front_door_temporal_admg_atom",
                0xFE30_0000,
                Mode::Frequentist,
                &CW_POSTERIOR_ALL,
                &cw_front_door_counterfactual(
                    &pin,
                    Structure::ContemporaneousAdmg(cw_front_door_admg()),
                ),
            );
        }
    });
}

/// Frequentist given-graph counterfactuals whose support row reports no interval.
#[doc = "antecedent-measurement-group 1916 grid"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/explicit/Frequentist/none counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.frequentist.none.l95.counterfactual_admg_given_frequentist_point.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/accepted/Frequentist/none counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.frequentist.none.l95.counterfactual_admg_given_frequentist_point.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/explicit/Frequentist/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.frequentist.none.l95.counterfactual_admg_given_frequentist_point.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/accepted/Frequentist/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.frequentist.none.l95.counterfactual_admg_given_frequentist_point.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/explicit/Frequentist/full counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.frequentist.none.l95.counterfactual_admg_given_frequentist_point.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/accepted/Frequentist/full counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.frequentist.none.l95.counterfactual_admg_given_frequentist_point.v2_validation_full.v2_structure_accepted"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_admg_given_frequentist_point() {
    let pin = cw_class_pin();
    cw_point(
        "counterfactual_admg_given_frequentist_point",
        "cross_world_front_door_admg",
        0xFE30_0010,
        &CW_GIVEN_ALL,
        &cw_front_door_counterfactual(&pin, Structure::Admg(cw_front_door_admg())),
    );
}

#[doc = "antecedent-measurement-group 1917 grid"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/explicit/Frequentist/none counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.frequentist.none.l95.counterfactual_temporal_admg_given_frequentist_point.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/accepted/Frequentist/none counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.frequentist.none.l95.counterfactual_temporal_admg_given_frequentist_point.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/explicit/Frequentist/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.frequentist.none.l95.counterfactual_temporal_admg_given_frequentist_point.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/accepted/Frequentist/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.frequentist.none.l95.counterfactual_temporal_admg_given_frequentist_point.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/explicit/Frequentist/full counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.frequentist.none.l95.counterfactual_temporal_admg_given_frequentist_point.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/accepted/Frequentist/full counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.frequentist.none.l95.counterfactual_temporal_admg_given_frequentist_point.v2_validation_full.v2_structure_accepted"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_temporal_admg_given_frequentist_point() {
    let pin = cw_class_pin();
    cw_point(
        "counterfactual_temporal_admg_given_frequentist_point",
        "cross_world_front_door_temporal_admg",
        0xFE30_0011,
        &CW_GIVEN_ALL,
        &cw_front_door_counterfactual(&pin, Structure::ContemporaneousAdmg(cw_front_door_admg())),
    );
}

#[doc = "antecedent-measurement-group 1918 grid"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/explicit/Frequentist/none counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.frequentist.none.l95.counterfactual_pag_given_frequentist_point.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/accepted/Frequentist/none counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.frequentist.none.l95.counterfactual_pag_given_frequentist_point.v2_validation_none.v2_structure_accepted"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_pag_given_frequentist_point() {
    let pin = cw_class_pin();
    cw_point(
        "counterfactual_pag_given_frequentist_point",
        "cross_world_side_path_pag",
        0xFE30_0012,
        &[(Explicit, RefuteSuite::None), (Accepted, RefuteSuite::None)],
        &cw_side_path_counterfactual(&pin, Structure::Pag(cw_side_path_pag())),
    );
}

/// The noiseless `x — y` line. Both DAG completions are scored; the published point is their mean.
fn cpdag_line() -> (TabularData, Structure, antecedent_core::CausalQuery) {
    let pin = cw_class_pin();
    let line = &pin["line"];
    let rows = line["rows"].as_u64().unwrap();
    let (intercept, slope) = (line["intercept"].as_f64().unwrap(), line["slope"].as_f64().unwrap());
    let x: Vec<f64> = (0..rows).map(|i| i as f64 / 20.0 - 2.0).collect();
    let y: Vec<f64> = x.iter().map(|value| intercept + slope * value).collect();
    let data = TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap();
    let mut graph = Cpdag::with_variables(2);
    graph.insert_undirected(d(0), d(1)).unwrap();
    (data, Structure::Cpdag(graph), cw_counterfactual(0, 1))
}

fn dag_counterfactual(
    treatment: u32,
    outcome: u32,
    active: f64,
    control: f64,
) -> antecedent_core::CausalQuery {
    antecedent_core::CausalQuery::Counterfactual(
        antecedent_core::CounterfactualQuery::new(
            v(outcome),
            std::sync::Arc::from([antecedent_core::Intervention::set(
                v(treatment),
                antecedent_core::Value::f64(active),
            )]),
        )
        .with_control_level(control),
    )
}

/// The staged static-kinds structural law with redrawn disturbances: `a = sin(0.71 i)`
/// (fixed design rows), `m = 2 a + e_m`, `y = 3 a + 4 m + e_y`, with `e_m` of variance 1/2 and
/// `e_y` of variance 0.005 (the mean squares of the fixture's `cos(1.13 i)` and
/// `0.1 sin(0.31 i)` jitter). With `confounded`, `z = cos(0.41 i)` joins as a parent of every
/// node (`a += 0.4 z`, `m += 0.5 z`, `y += 5 z`), the confounded fixture's law; the columns
/// are then `a, m, y, z`. The structural total effect of `a` on `y` is `3 + 4 * 2 = 11` either way.
fn staged_noise_table(n: usize, seed: u64, confounded: bool) -> TabularData {
    let mut noise = ValidationNoise(seed.max(1));
    let z: Vec<f64> = (0..n).map(|i| (i as f64 * 0.41).cos()).collect();
    let weight = if confounded { 1.0 } else { 0.0 };
    let a: Vec<f64> = (0..n).map(|i| (i as f64 * 0.71).sin() + 0.4 * weight * z[i]).collect();
    let mut m = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        m.push(2.0 * a[i] + 0.5 * weight * z[i] + std::f64::consts::FRAC_1_SQRT_2 * noise.next());
        y.push(3.0 * a[i] + 4.0 * m[i] + 5.0 * weight * z[i] + 0.005_f64.sqrt() * noise.next());
    }
    let mut columns = vec![("a", a), ("m", m), ("y", y)];
    if confounded {
        columns.push(("z", z));
    }
    TabularData::from_f64_columns(columns.iter().map(|(name, col)| (*name, col.as_slice())))
        .unwrap()
}

/// Seeded standard-normal stream matching the cross-world DAG validation table.
struct ValidationNoise(u64);

impl ValidationNoise {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        let uniform = (bits as f64 + 0.5) / (1_u64 << 53) as f64;
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        let other = (bits as f64 + 0.5) / (1_u64 << 53) as f64;
        (-2.0 * uniform.ln()).sqrt() * (2.0 * std::f64::consts::PI * other).cos()
    }
}

/// `z -> t -> y`, `z -> y`, slope 2, the validation fixture's mean unit effect 3.
fn validation_dag_counterfactual() -> (TabularData, Structure, antecedent_core::CausalQuery) {
    validation_dag_table(240, 20_241_029)
}

/// Rows of the validation design: `z_i = sin(1.37 i)`, `t_i = 0.6 z_i + cos(0.91 i)`,
/// `y_i = 1 + 2 t_i + z_i + 0.4 e_i` with standard-normal `e` drawn from `noise_seed`.
fn validation_dag_table(
    n: u32,
    noise_seed: u64,
) -> (TabularData, Structure, antecedent_core::CausalQuery) {
    let z: Vec<f64> = (0..n).map(|i| (f64::from(i) * 1.37).sin()).collect();
    let t: Vec<f64> = (0..n).zip(&z).map(|(i, z)| 0.6 * z + (f64::from(i) * 0.91).cos()).collect();
    // A zero xorshift state never moves.
    let mut noise = ValidationNoise(noise_seed.max(1));
    let y: Vec<f64> =
        t.iter().zip(&z).map(|(t, z)| 1.0 + 2.0 * t + z + 0.4 * noise.next()).collect();
    let data = TabularData::from_f64_columns([
        ("z", z.as_slice()),
        ("t", t.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    (
        data,
        Structure::Dag { nodes: 3, edges: vec![(0, 1), (0, 2), (1, 2)] },
        dag_counterfactual(1, 2, 1.5, 0.0),
    )
}

fn gcm_given(
    test: &'static str,
    dgp: &'static str,
    family: u64,
    truth: f64,
    tolerance: f64,
    variants: &[Variant],
    data: TabularData,
    structure: Structure,
    query: antecedent_core::CausalQuery,
) {
    gcm_point(
        test,
        dgp,
        family,
        truth,
        tolerance,
        "absolute_error_of_the_published_point",
        variants,
        |via| {
            structure
                .attach(
                    Study::tabular(data.clone())
                        .query(query.clone())
                        .inference(InferenceMode::Frequentist)
                        .refute(via.1)
                        .bootstrap_replicates(0),
                    via.0,
                )
                .build()
                .unwrap_or_else(|e| panic!("{test} {via:?}: {e}"))
        },
    );
}

#[doc = "antecedent-measurement-group 1919 once"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/explicit/Frequentist/none counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.frequentist.none.l95.counterfactual_cpdag_given_frequentist_point.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/accepted/Frequentist/none counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.frequentist.none.l95.counterfactual_cpdag_given_frequentist_point.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/explicit/Frequentist/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.frequentist.none.l95.counterfactual_cpdag_given_frequentist_point.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/accepted/Frequentist/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.frequentist.none.l95.counterfactual_cpdag_given_frequentist_point.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/explicit/Frequentist/full counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.frequentist.none.l95.counterfactual_cpdag_given_frequentist_point.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Cpdag/accepted/Frequentist/full counterfactual.mean_ite.point_accuracy cov.counterfactual.cpdag.frequentist.none.l95.counterfactual_cpdag_given_frequentist_point.v2_validation_full.v2_structure_accepted"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_cpdag_given_frequentist_point() {
    let (data, structure, query) = cpdag_line();
    gcm_given(
        "counterfactual_cpdag_given_frequentist_point",
        "cross_world_class_line",
        0xFE30_0013,
        1.0,
        1e-6,
        &CW_GIVEN_ALL,
        data,
        structure,
        query,
    );
}

#[doc = "antecedent-measurement-group 1920 grid"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/explicit/Frequentist/none counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.frequentist.none.l95.counterfactual_dag_given_none_frequentist_point.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/accepted/Frequentist/none counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.frequentist.none.l95.counterfactual_dag_given_none_frequentist_point.v2_validation_none.v2_structure_accepted"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_dag_given_none_frequentist_point() {
    staged_given_point(
        "counterfactual_dag_given_none_frequentist_point",
        "staged_static_kinds",
        0xFE30_0014,
        false,
    );
}

/// The staged static-kinds counterfactual with a confounder of every node, the confounded
/// fixture's law with its disturbances redrawn.
#[doc = "antecedent-measurement-group 2621 grid"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_dag_given_confounded_frequentist_point() {
    staged_given_point(
        "counterfactual_dag_given_confounded_frequentist_point",
        "staged_static_kinds_confounded",
        0xFE30_0018,
        true,
    );
}

// Repeated sampling of the staged static-kinds counterfactual: the design rows are fixed and the
// disturbances are redrawn each replicate (`staged_noise_table`), so the structural truth is the
// pin's `counterfactual_mean`, `(active - control) * 11` (the pins' closed-form oracle). The
// published mean unit effect of `do(a = active)` against `control` under the fitted linear
// mechanisms is `delta * (b_a + b_m g)`, `g` the slope of `m` on `a` (and `z`). Regressing `y` on
// `(1, a, [z], r_m)` with `r_m` the residual of `m` on `(1, a, [z])` leaves `a` orthogonal to
// `r_m`, so `b_a + b_m g` is exactly the OLS coefficient of `a` in `y ~ 1 + a [+ z]`, whose error
// is `sigma_tot / sqrt(sum a~^2)` with `sigma_tot^2 = 16 var(e_m) + var(e_y) = 8.005` and `a~` the
// residual of `a` on `(1, [z])`, `sum a~^2 ~ n / 2` (`sin(0.71 i)` is near orthogonal to
// `(1, cos(0.41 i))`). With `delta = 0.6`: `sd(sqrt(n) (estimate - truth)) = 0.6 * 2.829 *
// sqrt(2) = 2.40`, declared 2.5. At the base 500 rows the tolerance is `3 * 2.5 / sqrt(500) = 0.34`.
// The former 0.05 on the single deterministic-jitter table had no design basis: the pin is the
// structural law, which that table only approximates.
fn staged_given_point(test: &'static str, dgp: &'static str, family: u64, confounded: bool) {
    let pin: Value = if confounded {
        serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/estimate/staged_static_kinds/confounded.json"
        ))
    } else {
        serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/estimate/staged_static_kinds/expected.json"
        ))
    }
    .unwrap();
    let (control, active) = (pin["control"].as_f64().unwrap(), pin["active"].as_f64().unwrap());
    let truth = pin["counterfactual_mean"].as_f64().unwrap();
    let structure = if confounded {
        Structure::Dag { nodes: 4, edges: vec![(0, 1), (0, 2), (1, 2), (3, 0), (3, 1), (3, 2)] }
    } else {
        Structure::Dag { nodes: 3, edges: vec![(0, 1), (0, 2), (1, 2)] }
    };
    let query = dag_counterfactual(0, 2, active, control);
    let variants = [(Explicit, RefuteSuite::None), (Accepted, RefuteSuite::None)];
    measure_published_scalar(
        Cell { test, dgp, interval: "none", estimator: "gcm.fit", variants: variants.len() },
        &Target::new(truth),
        |rep, variant| {
            let seed = stream_seed(family, rep);
            let execution = variants[variant];
            let n = grid_rows(500);
            let study = structure
                .attach(
                    Study::tabular(staged_noise_table(n, seed, confounded))
                        .query(query.clone())
                        .inference(InferenceMode::Frequentist)
                        .refute(execution.1)
                        .bootstrap_replicates(0),
                    execution.0,
                )
                .build()
                .unwrap_or_else(|e| panic!("{test} {execution:?}: {e}"));
            let result = run_variant(&study, &ExecutionContext::for_tests(seed))
                .unwrap_or_else(|e| panic!("{test} {execution:?}: {e}"));
            (study, result)
        },
        |_| vec![[None, None]],
        ScalarAccuracy {
            level: 0.95,
            tolerance: PointTolerance::design_se(2.5),
            criterion: "absolute_effect_error_within_three_design_standard_errors",
            point: StudyResult::effect,
        },
    );
}

#[doc = "antecedent-measurement-group 1921 grid"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/explicit/Frequentist/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.frequentist.none.l95.counterfactual_dag_given_validation_frequentist_point.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/accepted/Frequentist/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.frequentist.none.l95.counterfactual_dag_given_validation_frequentist_point.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/explicit/Frequentist/full counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.frequentist.none.l95.counterfactual_dag_given_validation_frequentist_point.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/accepted/Frequentist/full counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.frequentist.none.l95.counterfactual_dag_given_validation_frequentist_point.v2_validation_full.v2_structure_accepted"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_dag_given_validation_frequentist_point() {
    // Repeated sampling of the validation design: the covariate and treatment rows are fixed,
    // the outcome noise is redrawn each replicate. The published mean unit effect of setting
    // `t = 1.5` against `t = 0` under the fitted linear mechanism is `1.5 * b`, `b` the OLS
    // slope of `y` on `t` given `z`. `Var(b) = 0.4^2 / sum r_i^2`, `r` the residual of `t` on
    // `(1, z)`; `cos(0.91 i)` is close to orthogonal to `(1, sin(1.37 i))`, so
    // `sum r_i^2 ~ n / 2` and `sd(sqrt(n) (1.5 b - 3)) = 1.5 * 0.4 * sqrt(2) = 0.85`, declared
    // 1.0. At the base 240 rows the tolerance is `3 * 1.0 / sqrt(240) = 0.19`. The former
    // 0.05 on the single seeded table was under one standard error (0.055): it held at that
    // seed, not by the design.
    let test = "counterfactual_dag_given_validation_frequentist_point";
    let variants = [
        (Explicit, RefuteSuite::Cheap),
        (Accepted, RefuteSuite::Cheap),
        (Explicit, RefuteSuite::Full),
        (Accepted, RefuteSuite::Full),
    ];
    let family = 0xFE30_0015;
    measure_published_scalar(
        Cell {
            test,
            dgp: "cross_world_dag_validation",
            interval: "none",
            estimator: "gcm.fit",
            variants: variants.len(),
        },
        &Target::new(3.0),
        |rep, variant| {
            let seed = stream_seed(family, rep);
            let execution = variants[variant];
            let n = u32::try_from(grid_rows(240)).unwrap();
            let (data, structure, query) = validation_dag_table(n, seed);
            let study = structure
                .attach(
                    Study::tabular(data)
                        .query(query)
                        .inference(InferenceMode::Frequentist)
                        .refute(execution.1)
                        .bootstrap_replicates(0),
                    execution.0,
                )
                .build()
                .unwrap_or_else(|e| panic!("{test} {execution:?}: {e}"));
            let result = run_variant(&study, &ExecutionContext::for_tests(seed))
                .unwrap_or_else(|e| panic!("{test} {execution:?}: {e}"));
            (study, result)
        },
        |_| vec![[None, None]],
        ScalarAccuracy {
            level: 0.95,
            tolerance: PointTolerance::design_se(1.0),
            criterion: "absolute_effect_error_within_three_design_standard_errors",
            point: StudyResult::effect,
        },
    );
}

/// The three-atom Dag posterior of the cross-world counterfactual fixture: the identifying
/// chain, the graph that drops the treatment edge, and a cyclic atom.
fn dag_mixture_posterior() -> GraphPosterior {
    GraphPosterior::from_atoms(
        3,
        vec![0.5, 0.3, 0.2],
        vec![
            directed_mask(3, &[(0, 1), (0, 2), (1, 2)]),
            directed_mask(3, &[(0, 2), (1, 2)]),
            directed_mask(3, &[(0, 1), (1, 2), (2, 0)]),
        ],
        vec![0.0; 9],
        vec![0.0; 9],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("x"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Dag)
}

#[doc = "antecedent-measurement-group 1922 once"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/graph_posterior/Frequentist/none counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.frequentist.none.l95.counterfactual_dag_graph_posterior_frequentist_point.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/graph_posterior/Frequentist/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.frequentist.none.l95.counterfactual_dag_graph_posterior_frequentist_point.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Dag/graph_posterior/Frequentist/full counterfactual.mean_ite.point_accuracy cov.counterfactual.dag.frequentist.none.l95.counterfactual_dag_graph_posterior_frequentist_point.v2_validation_full.v2_structure_graph_posterior"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_dag_graph_posterior_frequentist_point() {
    let pin: Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/cross_world_counterfactual_posterior/expected.json"
    ))
    .unwrap();
    let (data, _, query) = validation_dag_counterfactual();
    let graphs = dag_mixture_posterior();
    gcm_point(
        "counterfactual_dag_graph_posterior_frequentist_point",
        "cross_world_counterfactual_posterior",
        0xFE30_0016,
        pin["gaussian"]["expected"].as_f64().unwrap(),
        pin["gaussian"]["tolerance"].as_f64().unwrap(),
        "absolute_error_of_the_published_point",
        &CW_POSTERIOR_ALL,
        move |via| {
            Study::tabular(data.clone())
                .graph_posterior(graphs.clone())
                .query(query.clone())
                .inference(InferenceMode::Frequentist)
                .refute(via.1)
                .bootstrap_replicates(0)
                .build()
                .unwrap_or_else(|e| {
                    panic!("counterfactual_dag_graph_posterior_frequentist_point {via:?}: {e}")
                })
        },
    );
}

#[doc = "antecedent-measurement-group 819 grid"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/accepted/Bayesian/cheap counterfactual.mean_ite cov.counterfactual.admg.bayesian.posterior_quantile.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/accepted/Bayesian/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.bayesian.none.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/accepted/Bayesian/full counterfactual.mean_ite cov.counterfactual.admg.bayesian.posterior_quantile.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/accepted/Bayesian/full counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.bayesian.none.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/accepted/Bayesian/none counterfactual.mean_ite cov.counterfactual.admg.bayesian.posterior_quantile.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/accepted/Bayesian/none counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.bayesian.none.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/explicit/Bayesian/cheap counterfactual.mean_ite cov.counterfactual.admg.bayesian.posterior_quantile.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/explicit/Bayesian/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.bayesian.none.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/explicit/Bayesian/full counterfactual.mean_ite cov.counterfactual.admg.bayesian.posterior_quantile.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_full.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/explicit/Bayesian/full counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.bayesian.none.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_full.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/explicit/Bayesian/none counterfactual.mean_ite cov.counterfactual.admg.bayesian.posterior_quantile.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_none.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/explicit/Bayesian/none counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.bayesian.none.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_none.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/graph_posterior/Bayesian/cheap counterfactual.mean_ite cov.counterfactual.admg.bayesian.posterior_quantile.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/graph_posterior/Bayesian/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.bayesian.none.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/graph_posterior/Bayesian/full counterfactual.mean_ite cov.counterfactual.admg.bayesian.posterior_quantile.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/graph_posterior/Bayesian/full counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.bayesian.none.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/graph_posterior/Bayesian/none counterfactual.mean_ite cov.counterfactual.admg.bayesian.posterior_quantile.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Admg/graph_posterior/Bayesian/none counterfactual.mean_ite.point_accuracy cov.counterfactual.admg.bayesian.none.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/graph_posterior/Bayesian/cheap counterfactual.mean_ite cov.counterfactual.temporal_admg.bayesian.posterior_quantile.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/graph_posterior/Bayesian/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.bayesian.none.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/graph_posterior/Bayesian/full counterfactual.mean_ite cov.counterfactual.temporal_admg.bayesian.posterior_quantile.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/graph_posterior/Bayesian/full counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.bayesian.none.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/graph_posterior/Bayesian/none counterfactual.mean_ite cov.counterfactual.temporal_admg.bayesian.posterior_quantile.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/graph_posterior/Bayesian/none counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.bayesian.none.l95.counterfactual_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_admg_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        {
            let pin = cw_posterior_pin();
            cw_measure(
                "counterfactual_admg_graph_posterior_bayesian_coverage",
                "cross_world_front_door_admg_atom",
                0xFE30_0001,
                Mode::Bayesian,
                &CW_POSTERIOR_ALL,
                &cw_front_door_counterfactual(&pin, Structure::Admg(cw_front_door_admg())),
            );
        }
        {
            let pin = cw_posterior_pin();
            cw_measure(
                "counterfactual_admg_graph_posterior_bayesian_coverage",
                "cross_world_front_door_temporal_admg_atom",
                0xFE30_0001,
                Mode::Bayesian,
                &CW_POSTERIOR_ALL,
                &cw_front_door_counterfactual(
                    &pin,
                    Structure::ContemporaneousAdmg(cw_front_door_admg()),
                ),
            );
        }
        {
            let pin = cw_class_pin();
            cw_measure(
                "counterfactual_admg_graph_posterior_bayesian_coverage",
                "cross_world_front_door_admg",
                0xFE30_0001,
                Mode::Bayesian,
                &CW_GIVEN_ALL,
                &cw_front_door_counterfactual(&pin, Structure::Admg(cw_front_door_admg())),
            );
        }
    });
}

#[doc = "antecedent-measurement-group 820 grid"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/graph_posterior/Frequentist/none counterfactual.mean_ite cov.counterfactual.pag.frequentist.bootstrap_se.l95.counterfactual_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/graph_posterior/Frequentist/none counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.frequentist.none.l95.counterfactual_pag_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_pag_graph_posterior_frequentist_coverage() {
    let pin = cw_posterior_pin();
    cw_measure(
        "counterfactual_pag_graph_posterior_frequentist_coverage",
        "cross_world_side_path_pag_atom",
        0xFE30_0004,
        Mode::Frequentist,
        &[(Posterior, RefuteSuite::None)],
        &cw_side_path_counterfactual(&pin, Structure::Pag(cw_side_path_pag())),
    );
}

#[doc = "antecedent-measurement-group 821 grid"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/explicit/Bayesian/none counterfactual.mean_ite cov.counterfactual.pag.bayesian.posterior_quantile.l95.counterfactual_pag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/explicit/Bayesian/none counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.bayesian.none.l95.counterfactual_pag_graph_posterior_bayesian_coverage.v2_validation_none.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/accepted/Bayesian/none counterfactual.mean_ite cov.counterfactual.pag.bayesian.posterior_quantile.l95.counterfactual_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/accepted/Bayesian/none counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.bayesian.none.l95.counterfactual_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/graph_posterior/Bayesian/none counterfactual.mean_ite cov.counterfactual.pag.bayesian.posterior_quantile.l95.counterfactual_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/graph_posterior/Bayesian/none counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.bayesian.none.l95.counterfactual_pag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.published"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_pag_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        {
            let pin = cw_posterior_pin();
            cw_measure(
                "counterfactual_pag_graph_posterior_bayesian_coverage",
                "cross_world_side_path_pag_atom",
                0xFE30_0005,
                Mode::Bayesian,
                &[(Posterior, RefuteSuite::None)],
                &cw_side_path_counterfactual(&pin, Structure::Pag(cw_side_path_pag())),
            );
        }
        {
            let pin = cw_class_pin();
            cw_measure(
                "counterfactual_pag_graph_posterior_bayesian_coverage",
                "cross_world_side_path_pag",
                0xFE30_0005,
                Mode::Bayesian,
                &[(Explicit, RefuteSuite::None), (Accepted, RefuteSuite::None)],
                &cw_side_path_counterfactual(&pin, Structure::Pag(cw_side_path_pag())),
            );
        }
    });
}

#[doc = "antecedent-measurement-group 822 grid"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/accepted/Bayesian/cheap counterfactual.mean_ite cov.counterfactual.temporal_admg.bayesian.posterior_quantile.l95.counterfactual_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/accepted/Bayesian/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.bayesian.none.l95.counterfactual_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/accepted/Bayesian/full counterfactual.mean_ite cov.counterfactual.temporal_admg.bayesian.posterior_quantile.l95.counterfactual_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/accepted/Bayesian/full counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.bayesian.none.l95.counterfactual_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/accepted/Bayesian/none counterfactual.mean_ite cov.counterfactual.temporal_admg.bayesian.posterior_quantile.l95.counterfactual_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/accepted/Bayesian/none counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.bayesian.none.l95.counterfactual_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/explicit/Bayesian/cheap counterfactual.mean_ite cov.counterfactual.temporal_admg.bayesian.posterior_quantile.l95.counterfactual_temporal_admg_given_bayesian_coverage.v2_validation_cheap.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/explicit/Bayesian/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.bayesian.none.l95.counterfactual_temporal_admg_given_bayesian_coverage.v2_validation_cheap.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/explicit/Bayesian/full counterfactual.mean_ite cov.counterfactual.temporal_admg.bayesian.posterior_quantile.l95.counterfactual_temporal_admg_given_bayesian_coverage.v2_validation_full.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/explicit/Bayesian/full counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.bayesian.none.l95.counterfactual_temporal_admg_given_bayesian_coverage.v2_validation_full.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/explicit/Bayesian/none counterfactual.mean_ite cov.counterfactual.temporal_admg.bayesian.posterior_quantile.l95.counterfactual_temporal_admg_given_bayesian_coverage.v2_validation_none.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/TemporalAdmg/explicit/Bayesian/none counterfactual.mean_ite.point_accuracy cov.counterfactual.temporal_admg.bayesian.none.l95.counterfactual_temporal_admg_given_bayesian_coverage.v2_validation_none.published"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_temporal_admg_given_bayesian_coverage() {
    let pin = cw_class_pin();
    cw_measure(
        "counterfactual_temporal_admg_given_bayesian_coverage",
        "cross_world_front_door_temporal_admg",
        0xFE30_0007,
        Mode::Bayesian,
        &CW_GIVEN_ALL,
        &cw_front_door_counterfactual(&pin, Structure::ContemporaneousAdmg(cw_front_door_admg())),
    );
}

/// The natural direct effect on the `mediated_two_parents` PAG: the edges out of the roots
/// `c` and `w` are invisible, so the PAG admits candidates that add `c <-> t` or `w <-> m`, and
/// those identify the effect by different functionals. The execution publishes the class
/// identified set (product-posterior envelope at 0.90), measured against the natural direct
/// effect 0.38, which every candidate's functional takes on the table.
#[doc = "antecedent-measurement-group 823 grid"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Pag/explicit/Bayesian/cheap natural_direct_shared_exogenous cov.nested_counterfactual_effect.pag.bayesian.identified_set.l90.nested_counterfactual_effect_pag_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Pag/accepted/Bayesian/cheap natural_direct_shared_exogenous cov.nested_counterfactual_effect.pag.bayesian.identified_set.l90.nested_counterfactual_effect_pag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Pag/explicit/Bayesian/full natural_direct_shared_exogenous cov.nested_counterfactual_effect.pag.bayesian.identified_set.l90.nested_counterfactual_effect_pag_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Pag/accepted/Bayesian/full natural_direct_shared_exogenous cov.nested_counterfactual_effect.pag.bayesian.identified_set.l90.nested_counterfactual_effect_pag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Pag/explicit/Bayesian/none natural_direct_shared_exogenous cov.nested_counterfactual_effect.pag.bayesian.identified_set.l90.nested_counterfactual_effect_pag_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Pag/accepted/Bayesian/none natural_direct_shared_exogenous cov.nested_counterfactual_effect.pag.bayesian.identified_set.l90.nested_counterfactual_effect_pag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn nested_counterfactual_effect_pag_given_bayesian_coverage() {
    let pin = cw_class_pin();
    let design = cw_mediated_direct(&pin, Structure::Pag(cw_mediated_pag()));
    let test = "nested_counterfactual_effect_pag_given_bayesian_coverage";
    measure_identified_set(
        &SetCoordinate {
            test,
            dgp: "cross_world_mediated_two_parents_pag",
            family: 0xFE30_000B,
            mode: Mode::Bayesian,
            variants: &CW_GIVEN_ALL,
            target: "the population identified set, the point at the natural direct effect \
                     every candidate functional takes on the table",
        },
        design.truth,
        |seed, variant| cw_study(test, &design, Mode::Bayesian, seed, variant),
    );
}

#[doc = "antecedent-measurement-group 824 grid"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/explicit/Bayesian/cheap natural_direct_shared_exogenous cov.nested_counterfactual_effect.admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/explicit/Bayesian/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.bayesian.none.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/accepted/Bayesian/cheap natural_direct_shared_exogenous cov.nested_counterfactual_effect.admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/accepted/Bayesian/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.bayesian.none.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/graph_posterior/Bayesian/cheap natural_direct_shared_exogenous cov.nested_counterfactual_effect.admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/graph_posterior/Bayesian/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.bayesian.none.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/explicit/Bayesian/full natural_direct_shared_exogenous cov.nested_counterfactual_effect.admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/explicit/Bayesian/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.bayesian.none.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/accepted/Bayesian/full natural_direct_shared_exogenous cov.nested_counterfactual_effect.admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/accepted/Bayesian/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.bayesian.none.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/graph_posterior/Bayesian/full natural_direct_shared_exogenous cov.nested_counterfactual_effect.admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/graph_posterior/Bayesian/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.bayesian.none.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/explicit/Bayesian/none natural_direct_shared_exogenous cov.nested_counterfactual_effect.admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/explicit/Bayesian/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.bayesian.none.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/accepted/Bayesian/none natural_direct_shared_exogenous cov.nested_counterfactual_effect.admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/accepted/Bayesian/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.bayesian.none.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/graph_posterior/Bayesian/none natural_direct_shared_exogenous cov.nested_counterfactual_effect.admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/graph_posterior/Bayesian/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.bayesian.none.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/graph_posterior/Bayesian/cheap natural_direct_shared_exogenous cov.nested_counterfactual_effect.dag.bayesian.posterior_quantile.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/graph_posterior/Bayesian/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.bayesian.none.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/graph_posterior/Bayesian/none natural_direct_shared_exogenous cov.nested_counterfactual_effect.dag.bayesian.posterior_quantile.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/graph_posterior/Bayesian/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.bayesian.none.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        {
            let pin = cw_class_pin();
            cw_measure(
                "nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage",
                "cross_world_front_door_mediator_dag_atom",
                0xFE30_000D,
                Mode::Bayesian,
                &[(Posterior, RefuteSuite::None), (Posterior, RefuteSuite::Cheap)],
                &cw_front_door_direct(
                    &pin,
                    Structure::Dag { nodes: 3, edges: vec![(0, 1), (0, 2), (1, 2)] },
                ),
            );
        }
        {
            let pin = cw_class_pin();
            cw_measure(
                "nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage",
                "cross_world_front_door_mediator_admg",
                0xFE30_000D,
                Mode::Bayesian,
                &CW_GIVEN_ALL,
                &cw_front_door_direct(&pin, Structure::Admg(cw_mediator_admg())),
            );
        }
        {
            let pin = cw_class_pin();
            cw_measure(
                "nested_counterfactual_effect_dag_graph_posterior_bayesian_coverage",
                "cross_world_front_door_mediator_admg_atom",
                0xFE30_000D,
                Mode::Bayesian,
                &CW_POSTERIOR_ALL,
                &cw_front_door_direct(&pin, Structure::Admg(cw_mediator_admg())),
            );
        }
    });
}

#[doc = "antecedent-measurement-group 825 grid"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/explicit/Bayesian/cheap natural_direct_shared_exogenous cov.nested_counterfactual_effect.temporal_admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/explicit/Bayesian/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.bayesian.none.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/accepted/Bayesian/cheap natural_direct_shared_exogenous cov.nested_counterfactual_effect.temporal_admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/accepted/Bayesian/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.bayesian.none.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/graph_posterior/Bayesian/cheap natural_direct_shared_exogenous cov.nested_counterfactual_effect.temporal_admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/graph_posterior/Bayesian/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.bayesian.none.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/explicit/Bayesian/full natural_direct_shared_exogenous cov.nested_counterfactual_effect.temporal_admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/explicit/Bayesian/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.bayesian.none.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/accepted/Bayesian/full natural_direct_shared_exogenous cov.nested_counterfactual_effect.temporal_admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/accepted/Bayesian/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.bayesian.none.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/graph_posterior/Bayesian/full natural_direct_shared_exogenous cov.nested_counterfactual_effect.temporal_admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/graph_posterior/Bayesian/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.bayesian.none.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/explicit/Bayesian/none natural_direct_shared_exogenous cov.nested_counterfactual_effect.temporal_admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/explicit/Bayesian/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.bayesian.none.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/accepted/Bayesian/none natural_direct_shared_exogenous cov.nested_counterfactual_effect.temporal_admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/accepted/Bayesian/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.bayesian.none.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/graph_posterior/Bayesian/none natural_direct_shared_exogenous cov.nested_counterfactual_effect.temporal_admg.bayesian.posterior_quantile.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/graph_posterior/Bayesian/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.bayesian.none.l95.nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        {
            let pin = cw_class_pin();
            cw_measure(
                "nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage",
                "cross_world_front_door_mediator_temporal_admg_atom",
                0xFE30_000F,
                Mode::Bayesian,
                &CW_POSTERIOR_ALL,
                &cw_front_door_direct(&pin, Structure::ContemporaneousAdmg(cw_mediator_admg())),
            );
        }
        {
            let pin = cw_class_pin();
            cw_measure(
                "nested_counterfactual_effect_temporal_admg_graph_posterior_bayesian_coverage",
                "cross_world_front_door_mediator_temporal_admg",
                0xFE30_000F,
                Mode::Bayesian,
                &CW_GIVEN_ALL,
                &cw_front_door_direct(&pin, Structure::ContemporaneousAdmg(cw_mediator_admg())),
            );
        }
    });
}

#[doc = "antecedent-measurement-group 826 grid"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/explicit/Bayesian/cheap natural_direct_shared_exogenous cov.nested_counterfactual_effect.cpdag.bayesian.posterior_quantile.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/explicit/Bayesian/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.bayesian.none.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/accepted/Bayesian/cheap natural_direct_shared_exogenous cov.nested_counterfactual_effect.cpdag.bayesian.posterior_quantile.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/accepted/Bayesian/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.bayesian.none.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/graph_posterior/Bayesian/cheap natural_direct_shared_exogenous cov.nested_counterfactual_effect.cpdag.bayesian.posterior_quantile.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/graph_posterior/Bayesian/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.bayesian.none.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/explicit/Bayesian/full natural_direct_shared_exogenous cov.nested_counterfactual_effect.cpdag.bayesian.posterior_quantile.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/explicit/Bayesian/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.bayesian.none.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/accepted/Bayesian/full natural_direct_shared_exogenous cov.nested_counterfactual_effect.cpdag.bayesian.posterior_quantile.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/accepted/Bayesian/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.bayesian.none.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/graph_posterior/Bayesian/full natural_direct_shared_exogenous cov.nested_counterfactual_effect.cpdag.bayesian.posterior_quantile.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/graph_posterior/Bayesian/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.bayesian.none.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/explicit/Bayesian/none natural_direct_shared_exogenous cov.nested_counterfactual_effect.cpdag.bayesian.posterior_quantile.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/explicit/Bayesian/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.bayesian.none.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/accepted/Bayesian/none natural_direct_shared_exogenous cov.nested_counterfactual_effect.cpdag.bayesian.posterior_quantile.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/accepted/Bayesian/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.bayesian.none.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/graph_posterior/Bayesian/none natural_direct_shared_exogenous cov.nested_counterfactual_effect.cpdag.bayesian.posterior_quantile.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/graph_posterior/Bayesian/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.bayesian.none.l95.nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        {
            let pin = cw_class_pin();
            cw_measure(
                "nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage",
                "cross_world_two_mediators_cpdag_atom",
                0xFE30_0010,
                Mode::Bayesian,
                &CW_POSTERIOR_ALL,
                &cw_two_mediators_direct(&pin, Structure::Cpdag(cw_two_mediators_cpdag())),
            );
        }
        {
            let pin = cw_class_pin();
            cw_measure(
                "nested_counterfactual_effect_cpdag_graph_posterior_bayesian_coverage",
                "cross_world_two_mediators_cpdag",
                0xFE30_0010,
                Mode::Bayesian,
                &CW_GIVEN_ALL,
                &cw_two_mediators_direct(&pin, Structure::Cpdag(cw_two_mediators_cpdag())),
            );
        }
    });
}

/// Frequentist natural direct effect on an ADMG. The cell publishes the plug-in
/// point and no interval (`interval = ["none"]` on the support row). The row is
/// staged, so the study runs on a development build, which executes the route
/// and records the refusal the release build would make.
#[doc = "antecedent-measurement-group 1897 grid"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/explicit/Frequentist/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.frequentist.none.l95.nested_counterfactual_effect_admg_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/accepted/Frequentist/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.frequentist.none.l95.nested_counterfactual_effect_admg_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/explicit/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.frequentist.none.l95.nested_counterfactual_effect_admg_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/accepted/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.frequentist.none.l95.nested_counterfactual_effect_admg_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/explicit/Frequentist/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.frequentist.none.l95.nested_counterfactual_effect_admg_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/accepted/Frequentist/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.frequentist.none.l95.nested_counterfactual_effect_admg_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/graph_posterior/Frequentist/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.frequentist.none.l95.nested_counterfactual_effect_admg_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/graph_posterior/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.frequentist.none.l95.nested_counterfactual_effect_admg_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Admg/graph_posterior/Frequentist/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.admg.frequentist.none.l95.nested_counterfactual_effect_admg_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn nested_counterfactual_effect_admg_frequentist_coverage() {
    sharing_base(|| {
        {
            let pin = cw_class_pin();
            cw_point(
                "nested_counterfactual_effect_admg_frequentist_coverage",
                "cross_world_front_door_mediator_admg",
                0xFE30_0011,
                &CW_GIVEN_ALL,
                &cw_front_door_direct(&pin, Structure::Admg(cw_mediator_admg())),
            );
        }
        {
            let pin = cw_class_pin();
            cw_point(
                "nested_counterfactual_effect_admg_frequentist_coverage",
                "cross_world_front_door_mediator_admg_atom",
                0xFE30_0011,
                &CW_POSTERIOR_ALL,
                &cw_front_door_direct(&pin, Structure::Admg(cw_mediator_admg())),
            );
        }
    });
}

/// Orthonormal centred columns, orthogonal to centred `t` and to each other.
/// The direct-effect route was checked on this design (`cross_world_dag_validation`).
fn linear_nested_noise(seed: u64, t: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = t.len();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let center = |v: &mut [f64]| {
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        for x in v.iter_mut() {
            *x -= mean;
        }
    };
    let mut tc = t.to_vec();
    center(&mut tc);
    let mut noise = gaussian(seed);
    let mut a: Vec<f64> = (0..n).map(|_| noise()).collect();
    center(&mut a);
    let k = dot(&a, &tc) / dot(&tc, &tc);
    a.iter_mut().zip(&tc).for_each(|(x, y)| *x -= k * y);
    let mut b: Vec<f64> = (0..n).map(|_| noise()).collect();
    center(&mut b);
    let kt = dot(&b, &tc) / dot(&tc, &tc);
    let ka = dot(&b, &a) / dot(&a, &a);
    for i in 0..n {
        b[i] -= kt * tc[i] + ka * a[i];
    }
    let unit = |v: &mut [f64]| {
        let rms = (dot(v, v) / v.len() as f64).sqrt();
        for x in v.iter_mut() {
            *x /= rms;
        }
    };
    unit(&mut a);
    unit(&mut b);
    (a, b)
}

/// Columns `t, m, y`: `m = 0.8 t + 0.5 a`, `y = 0.3 t + 1.2 m + 0.5 b`.
/// The natural direct effect is the outcome slope on `t`, 0.3.
fn linear_nested_table(seed: u64, n: usize) -> TabularData {
    let t: Vec<f64> = (0..n).map(|i| (i % 2) as f64 + 0.3 * (i as f64 * 0.91).sin()).collect();
    let (a, b) = linear_nested_noise(seed, &t);
    let m: Vec<f64> = t.iter().zip(&a).map(|(t, a)| 0.8 * t + 0.5 * a).collect();
    let y: Vec<f64> = (0..n).map(|i| 0.3 * t[i] + 1.2 * m[i] + 0.5 * b[i]).collect();
    TabularData::from_f64_columns([("t", t.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())])
        .unwrap()
}

/// The structural direct effect pinned by `cross_world_dag_validation`.
fn linear_nested_truth() -> f64 {
    let pin: Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/cross_world_dag_validation/expected.json"
    ))
    .unwrap();
    pin["nested"]["structural_direct_effect"].as_f64().unwrap()
}

/// Score the given-DAG natural direct effect. The support row names
/// `mediation.linear` and `interval = ["none"]` for both inference modes: the
/// frequentist point and the conjugate posterior mean, with no sampling interval.
fn linear_nested_point(
    test: &'static str,
    dgp: &'static str,
    family: u64,
    bayesian: bool,
    variants: &[Variant],
) {
    let truth = linear_nested_truth();
    measure_published_scalar(
        Cell {
            test,
            dgp,
            interval: "none",
            estimator: "mediation.linear",
            variants: variants.len(),
        },
        &Target::new(truth),
        |rep, variant| {
            let seed = stream_seed(family, rep);
            let (via, suite) = variants[variant];
            let graph = Structure::dag(3, &[(0, 1), (0, 2), (1, 2)]);
            let inference = if bayesian {
                InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(smoke_budget(64, 40)))
            } else {
                InferenceMode::Frequentist
            };
            let builder = Study::tabular(linear_nested_table(seed, grid_rows(1_200)))
                .query(cw_nested(0, 1, 2))
                .inference(inference)
                .refute(suite)
                .bootstrap_replicates(0);
            let builder = match via {
                Explicit => builder.graph(graph),
                Accepted => builder.graph(AcceptedGraph::from(graph)),
                Posterior => panic!("{test}: the linear route has no posterior cell here"),
            };
            let study = builder.build().unwrap_or_else(|e| panic!("{test} {via:?} {suite:?}: {e}"));
            let result = run_variant(&study, &ExecutionContext::for_tests(seed))
                .unwrap_or_else(|e| panic!("{test} {via:?} {suite:?}: {e}"));
            (study, result)
        },
        |_| vec![[None, None]],
        ScalarAccuracy {
            level: 0.95,
            // The design's noise columns are orthogonalised against `t` and each other, so the
            // regression's direct effect has no sampling error at any grid point (it is exactly
            // 0.3 up to rounding; the Bayesian posterior mean differs by prior shrinkage of
            // order 1e-3). `unit_sd = .1` is a scale far above that and keeps the tolerance
            // `3 * .1 / sqrt(600) = .012` at the smallest grid point (1200 base rows / 2)
            // well below the truth 0.3.
            tolerance: PointTolerance::design_se(0.1),
            criterion: "absolute_linear_direct_effect_error_within_three_design_standard_errors",
            point: StudyResult::effect,
        },
    );
}

/// A DAG posterior admits no full validation cell. The given-graph frequentist
/// cells publish `mediation.linear` on a linear-Gaussian law, not this plug-in,
/// so this study scores only the posterior atoms' point.
#[doc = "antecedent-measurement-group 1901 grid"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/graph_posterior/Frequentist/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.frequentist.none.l95.nested_counterfactual_effect_dag_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/graph_posterior/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.frequentist.none.l95.nested_counterfactual_effect_dag_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn nested_counterfactual_effect_dag_frequentist_coverage() {
    let pin = cw_class_pin();
    cw_point(
        "nested_counterfactual_effect_dag_frequentist_coverage",
        "cross_world_front_door_mediator_dag_atom",
        0xFE30_0012,
        &[(Posterior, RefuteSuite::None), (Posterior, RefuteSuite::Cheap)],
        &cw_front_door_direct(
            &pin,
            Structure::Dag { nodes: 3, edges: vec![(0, 1), (0, 2), (1, 2)] },
        ),
    );
}

/// Given-DAG natural direct effect under `mediation.linear`. The row publishes
/// the plug-in point and no interval, on the explicit graph and its accepted twin.
#[doc = "antecedent-measurement-group 1902 grid"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/explicit/Frequentist/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.frequentist.none.l95.nested_counterfactual_effect_dag_linear_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/accepted/Frequentist/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.frequentist.none.l95.nested_counterfactual_effect_dag_linear_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/explicit/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.frequentist.none.l95.nested_counterfactual_effect_dag_linear_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/accepted/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.frequentist.none.l95.nested_counterfactual_effect_dag_linear_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/explicit/Frequentist/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.frequentist.none.l95.nested_counterfactual_effect_dag_linear_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/accepted/Frequentist/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.frequentist.none.l95.nested_counterfactual_effect_dag_linear_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn nested_counterfactual_effect_dag_linear_frequentist_coverage() {
    linear_nested_point(
        "nested_counterfactual_effect_dag_linear_frequentist_coverage",
        "linear_gaussian_mediation_direct_effect",
        0xFE30_0016,
        false,
        &CW_GIVEN_ALL,
    );
}

/// Conjugate posterior mean of the same direct effect. The Bayesian row likewise
/// publishes no sampling interval.
#[doc = "antecedent-measurement-group 1903 grid"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/explicit/Bayesian/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.bayesian.none.l95.nested_counterfactual_effect_dag_linear_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/accepted/Bayesian/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.bayesian.none.l95.nested_counterfactual_effect_dag_linear_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/explicit/Bayesian/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.bayesian.none.l95.nested_counterfactual_effect_dag_linear_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/accepted/Bayesian/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.bayesian.none.l95.nested_counterfactual_effect_dag_linear_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/explicit/Bayesian/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.bayesian.none.l95.nested_counterfactual_effect_dag_linear_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/accepted/Bayesian/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.bayesian.none.l95.nested_counterfactual_effect_dag_linear_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn nested_counterfactual_effect_dag_linear_bayesian_coverage() {
    linear_nested_point(
        "nested_counterfactual_effect_dag_linear_bayesian_coverage",
        "linear_gaussian_mediation_direct_effect",
        0xFE30_0017,
        true,
        &CW_GIVEN_ALL,
    );
}

#[doc = "antecedent-measurement-group 1898 grid"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/explicit/Frequentist/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.frequentist.none.l95.nested_counterfactual_effect_cpdag_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/accepted/Frequentist/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.frequentist.none.l95.nested_counterfactual_effect_cpdag_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/explicit/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.frequentist.none.l95.nested_counterfactual_effect_cpdag_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/accepted/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.frequentist.none.l95.nested_counterfactual_effect_cpdag_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/explicit/Frequentist/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.frequentist.none.l95.nested_counterfactual_effect_cpdag_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/accepted/Frequentist/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.frequentist.none.l95.nested_counterfactual_effect_cpdag_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/graph_posterior/Frequentist/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.frequentist.none.l95.nested_counterfactual_effect_cpdag_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/graph_posterior/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.frequentist.none.l95.nested_counterfactual_effect_cpdag_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Cpdag/graph_posterior/Frequentist/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.cpdag.frequentist.none.l95.nested_counterfactual_effect_cpdag_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn nested_counterfactual_effect_cpdag_frequentist_coverage() {
    sharing_base(|| {
        {
            let pin = cw_class_pin();
            cw_point(
                "nested_counterfactual_effect_cpdag_frequentist_coverage",
                "cross_world_two_mediators_cpdag",
                0xFE30_0013,
                &CW_GIVEN_ALL,
                &cw_two_mediators_direct(&pin, Structure::Cpdag(cw_two_mediators_cpdag())),
            );
        }
        {
            let pin = cw_class_pin();
            cw_point(
                "nested_counterfactual_effect_cpdag_frequentist_coverage",
                "cross_world_two_mediators_cpdag_atom",
                0xFE30_0013,
                &CW_POSTERIOR_ALL,
                &cw_two_mediators_direct(&pin, Structure::Cpdag(cw_two_mediators_cpdag())),
            );
        }
    });
}

#[doc = "antecedent-measurement-group 1899 grid"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/explicit/Frequentist/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.frequentist.none.l95.nested_counterfactual_effect_temporal_admg_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/accepted/Frequentist/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.frequentist.none.l95.nested_counterfactual_effect_temporal_admg_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/explicit/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.frequentist.none.l95.nested_counterfactual_effect_temporal_admg_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/accepted/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.frequentist.none.l95.nested_counterfactual_effect_temporal_admg_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/explicit/Frequentist/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.frequentist.none.l95.nested_counterfactual_effect_temporal_admg_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/accepted/Frequentist/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.frequentist.none.l95.nested_counterfactual_effect_temporal_admg_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/graph_posterior/Frequentist/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.frequentist.none.l95.nested_counterfactual_effect_temporal_admg_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/graph_posterior/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.frequentist.none.l95.nested_counterfactual_effect_temporal_admg_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/TemporalAdmg/graph_posterior/Frequentist/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.temporal_admg.frequentist.none.l95.nested_counterfactual_effect_temporal_admg_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn nested_counterfactual_effect_temporal_admg_frequentist_coverage() {
    sharing_base(|| {
        {
            let pin = cw_class_pin();
            cw_point(
                "nested_counterfactual_effect_temporal_admg_frequentist_coverage",
                "cross_world_front_door_mediator_temporal_admg",
                0xFE30_0014,
                &CW_GIVEN_ALL,
                &cw_front_door_direct(&pin, Structure::ContemporaneousAdmg(cw_mediator_admg())),
            );
        }
        {
            let pin = cw_class_pin();
            cw_point(
                "nested_counterfactual_effect_temporal_admg_frequentist_coverage",
                "cross_world_front_door_mediator_temporal_admg_atom",
                0xFE30_0014,
                &CW_POSTERIOR_ALL,
                &cw_front_door_direct(&pin, Structure::ContemporaneousAdmg(cw_mediator_admg())),
            );
        }
    });
}

/// Frequentist natural direct effect on a PAG. The support row publishes one
/// functional and no interval, including a one-atom posterior of that PAG.
/// The row is staged, so the study runs on a development build.
#[doc = "antecedent-measurement-group 1900 grid"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Pag/explicit/Frequentist/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.pag.frequentist.none.l95.nested_counterfactual_effect_pag_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Pag/accepted/Frequentist/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.pag.frequentist.none.l95.nested_counterfactual_effect_pag_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Pag/explicit/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.pag.frequentist.none.l95.nested_counterfactual_effect_pag_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Pag/accepted/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.pag.frequentist.none.l95.nested_counterfactual_effect_pag_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Pag/explicit/Frequentist/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.pag.frequentist.none.l95.nested_counterfactual_effect_pag_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Pag/accepted/Frequentist/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.pag.frequentist.none.l95.nested_counterfactual_effect_pag_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Pag/graph_posterior/Frequentist/none natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.pag.frequentist.none.l95.nested_counterfactual_effect_pag_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Pag/graph_posterior/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.pag.frequentist.none.l95.nested_counterfactual_effect_pag_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Pag/graph_posterior/Frequentist/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.pag.frequentist.none.l95.nested_counterfactual_effect_pag_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn nested_counterfactual_effect_pag_frequentist_coverage() {
    sharing_base(|| {
        {
            let pin = cw_class_pin();
            cw_point(
                "nested_counterfactual_effect_pag_frequentist_coverage",
                "cross_world_mediated_two_parents_pag",
                0xFE30_0015,
                &CW_GIVEN_ALL,
                &cw_mediated_direct(&pin, Structure::Pag(cw_mediated_pag())),
            );
        }
        {
            let pin = cw_class_pin();
            cw_point(
                "nested_counterfactual_effect_pag_frequentist_coverage",
                "cross_world_mediated_two_parents_pag_atom",
                0xFE30_0015,
                &CW_POSTERIOR_ALL,
                &cw_mediated_direct(&pin, Structure::Pag(cw_mediated_pag())),
            );
        }
    });
}

// ---------------------------------------------------------------- effects
//
// The average effect and the modifier-averaged conditional effect: the front-door
// average effect on an ADMG and on its contemporaneous `TemporalAdmg`, the
// modifier-averaged contrast on a latent-confounded ADMG and its `TemporalAdmg`, and the
// Bayesian average effect on a DAG under both estimators a DAG offers it (`bayesian.gcomp`
// by default, `functional.effect` when the general identifier is selected).
//
// Every execution reports one scalar: the effect estimate (for a conditional effect the
// contrast averaged over the observed modifier law, `Σ_z P(z) τ(z)`; no per-stratum
// interval is published), with the primary interval `primary_interval_binding` selects
// for it. A `TemporalAdmg` functional reads the rows as the consecutive times of one
// series (`Study::functional_row_resampling`): its Frequentist SE is the circular
// row-block bootstrap SE (`FunctionalEffect::estimate` marks the estimate with the
// `RowBlock` family, so the interval is `circular_block_se`), and its Bayesian bootstrap
// shares one Dirichlet weight per block (still `posterior_quantile`). A graph posterior
// of one atom adopts that atom's uncertainty and posterior whole (`atom_mix`,
// `atom_route_posterior`), so it reports the interval its atom reports.

/// Base sample size of the front-door population. Its rarest cell (`t = 1, m = 1,
/// y = 0`) has mass 24/1000, so at the smallest grid point (`n = 700`) some cell is
/// missing with probability at most `8 · 0.976^700 ≈ 3e-7`.
const AE_FRONTDOOR_N: usize = 1400;

/// Base sample size of the modifier-strata population. Its rarest cell has mass 8/180,
/// so at the smallest grid point (`n = 500`) some cell is missing with probability at
/// most `8 · (1 − 8/180)^500 ≈ 1e-9`.
const AE_STRATA_N: usize = 1000;

/// Base sample size of the linear-Gaussian DAG law (as its default-validation
/// coverage test measures it).
const AE_LINEAR_N: usize = 500;

/// `assurance/verification/conformance/estimate/admg_frontdoor_functional`: the enumerated binary front-door
/// table (columns `t, m, y`, 1000 rows).
fn ae_frontdoor_fixture() -> &'static Value {
    static FIXTURE: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    FIXTURE.get_or_init(|| {
        serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/estimate/admg_frontdoor_functional/expected.json"
        ))
        .unwrap()
    })
}

/// `assurance/verification/conformance/estimate/admg_conditional_strata`: the enumerated `(z, x, y)` table
/// (180 rows) whose two modifier strata carry different effects.
fn ae_strata_fixture() -> &'static Value {
    static FIXTURE: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    FIXTURE.get_or_init(|| {
        serde_json::from_str(include_str!(
            "../../../assurance/verification/conformance/estimate/admg_conditional_strata/expected.json"
        ))
        .unwrap()
    })
}

fn ae_frontdoor_population() -> &'static Population {
    static POPULATION: std::sync::OnceLock<Population> = std::sync::OnceLock::new();
    POPULATION.get_or_init(|| Population::from_contingency(ae_frontdoor_fixture()))
}

fn ae_strata_population() -> &'static Population {
    static POPULATION: std::sync::OnceLock<Population> = std::sync::OnceLock::new();
    POPULATION.get_or_init(|| {
        let fixture = ae_strata_fixture();
        Population::from_table(&fixture["columns"], &fixture["table"])
    })
}

/// `n` rows of the front-door population (columns `t`(0), `m`(1), `y`(2)).
fn ae_frontdoor_data(n: usize, seed: u64) -> TabularData {
    ae_frontdoor_population().sample(n, seed)
}

/// `n` rows of the modifier-strata population (columns `z`(0), `x`(1), `y`(2)).
fn ae_strata_data(n: usize, seed: u64) -> TabularData {
    ae_strata_population().sample(n, seed)
}

/// Population front-door average effect of the enumerated table. `P(T = 1) = 0.3`,
/// `P(M = 1 | T = 0) = 0.2`, `P(M = 1 | T = 1) = 0.8`, `P(Y = 1 | M, T)` is `0.1, 0.5` at
/// `M = 0` and `0.6, 0.9` at `M = 1` (for `T = 0, 1`). With
/// `g(m) = Σ_t' P(t') P(Y = 1 | t', m)`: `g(0) = 0.7·0.1 + 0.3·0.5 = 0.22`,
/// `g(1) = 0.7·0.6 + 0.3·0.9 = 0.69`, so the effect is
/// `[0.2 g(0) + 0.8 g(1)] − [0.8 g(0) + 0.2 g(1)] = 0.6 · 0.47 = 0.282` exactly.
fn ae_frontdoor_truth() -> f64 {
    ae_frontdoor_fixture()["frequentist"]["expected_ate"].as_f64().unwrap()
}

/// Population modifier-averaged effect of the strata table:
/// `Σ_z P(z) (E[y | x = 1, z] − E[y | x = 0, z])` with `P(z = 0) = 80/180`, stratum effect
/// `25/40 − 10/40 = 0.375`, and `P(z = 1) = 100/180`, stratum effect `52/60 − 28/40 = 1/6`:
/// `(4/9)(3/8) + (5/9)(1/6) = 7/27`. On the complete DAG `z → x → y`, `z → y` it is also
/// the population average effect of `x` on `y` (the back-door formula over `z`).
fn ae_strata_truth() -> f64 {
    ae_strata_fixture()["expected_ate"].as_f64().unwrap()
}

/// A three-node ADMG with the given directed and bidirected edges.
fn ae_admg(directed: &[(u32, u32)], bidirected: &[(u32, u32)]) -> Admg {
    let mut graph = Admg::with_variables(3);
    for &(from, to) in directed {
        graph.insert_directed(d(from), d(to)).unwrap();
    }
    for &(a, b) in bidirected {
        graph.insert_bidirected(d(a), d(b)).unwrap();
    }
    graph
}

/// The front-door ADMG `t → m → y`, `t ↔ y`.
fn ae_frontdoor_admg() -> Admg {
    ae_admg(&[(0, 1), (1, 2)], &[(0, 2)])
}

/// `z → x`, `z → y`, `x → y`, `z ↔ x`: a latent common cause of the modifier and the
/// treatment; conditioning on `z` closes every back-door path of `x → y`.
fn ae_bow_admg() -> Admg {
    ae_admg(&[(0, 1), (0, 2), (1, 2)], &[(0, 1)])
}

/// `z → x → y`, `z ↔ y`: latent-confounded without a bow, so a posterior adjacency atom
/// encodes it; conditioning on `z` closes `x ← z ↔ y`, and the identified contrast is the
/// same stratified difference.
fn ae_posterior_admg() -> Admg {
    ae_admg(&[(0, 1), (1, 2)], &[(0, 2)])
}

/// One law of this family: how a replicate's rows are drawn, the structure and query
/// they are analysed under, and the estimator and truth of the reported effect.
struct AeDesign {
    dgp: &'static str,
    base_n: usize,
    data: fn(usize, u64) -> TabularData,
    structure: Structure,
    query: antecedent_core::CausalQuery,
    /// Select the general identifier (routes a DAG average effect to `functional.effect`).
    general_id: bool,
    /// The structure is a `TemporalAdmg`: the Frequentist SE is a row-block bootstrap SE.
    temporal: bool,
    estimator: &'static str,
    truth: f64,
    /// The `sqrt(n)`-scale sd of the plug-in on the law (delta method on the cell masses, or
    /// the regression coefficient's sd), with a margin of about 20%.
    unit_sd: f64,
}

fn ae_frontdoor_query() -> antecedent_core::CausalQuery {
    antecedent_core::CausalQuery::AverageEffect(antecedent_core::AverageEffectQuery::with_levels(
        v(0),
        v(2),
        0.0,
        1.0,
    ))
}

fn ae_conditional_query() -> antecedent_core::CausalQuery {
    antecedent_core::CausalQuery::ConditionalEffect(
        antecedent_core::ConditionalEffectQuery::try_new(
            antecedent_core::AverageEffectQuery::binary_ate(v(1), v(2))
                .with_effect_modifiers(vec![v(0)]),
        )
        .unwrap(),
    )
}

/// The front-door average effect on the ADMG, or on its contemporaneous `TemporalAdmg`.
fn ae_frontdoor_design(temporal: bool) -> AeDesign {
    let graph = ae_frontdoor_admg();
    AeDesign {
        dgp: "admg_frontdoor_functional_population",
        base_n: AE_FRONTDOOR_N,
        data: ae_frontdoor_data,
        structure: if temporal {
            Structure::ContemporaneousAdmg(graph)
        } else {
            Structure::Admg(graph)
        },
        query: ae_frontdoor_query(),
        general_id: false,
        temporal,
        estimator: FUNCTIONAL,
        truth: ae_frontdoor_truth(),
        // Delta method on the 8 cell masses of the front-door formula: sd .80, declared 1.0;
        // smallest grid point 700 rows: tolerance `3 / 26.5 = .113`, truth .282.
        unit_sd: 1.0,
    }
}

/// The modifier-averaged conditional effect: a given graph is the bow ADMG, a posterior
/// atom the bow-free ADMG; `temporal` lifts either to its contemporaneous `TemporalAdmg`.
fn ae_conditional_design(temporal: bool, posterior: bool) -> AeDesign {
    let graph = if posterior { ae_posterior_admg() } else { ae_bow_admg() };
    AeDesign {
        dgp: "admg_conditional_strata_population",
        base_n: AE_STRATA_N,
        data: ae_strata_data,
        structure: if temporal {
            Structure::ContemporaneousAdmg(graph)
        } else {
            Structure::Admg(graph)
        },
        query: ae_conditional_query(),
        general_id: false,
        temporal,
        estimator: FUNCTIONAL,
        truth: ae_strata_truth(),
        // Delta method on the cell masses of `Sum_z P(z) (E[y | x=1, z] - E[y | x=0, z])`
        // (weights from the sample's own modifier law): sd .89, declared 1.1; smallest grid
        // point 500 rows: tolerance `3 * 1.1 / 22.4 = .148`, truth 7/27 = .259.
        unit_sd: 1.1,
    }
}

/// The Bayesian DAG average effect under its default estimator `bayesian.gcomp`: the
/// linear-Gaussian law of `common::static_dgp::linear_ate_data` (columns `t`(0), `y`(1),
/// `z`(2); `z ~ N(0,1)`, `t ~ Bern(σ(−0.8 + z))`, `y = 2t + z + N(0,1)`), whose average
/// effect is exactly 2 on the DAG `z → t`, `z → y`, `t → y`.
fn ae_dag_gcomp_design() -> AeDesign {
    AeDesign {
        dgp: "crates/antecedent/tests/common/static_dgp.rs::linear_ate_data",
        base_n: AE_LINEAR_N,
        data: common::static_dgp::linear_ate_data,
        structure: Structure::Dag { nodes: 3, edges: vec![(2, 0), (2, 1), (0, 1)] },
        query: antecedent_core::CausalQuery::AverageEffect(
            antecedent_core::AverageEffectQuery::binary_ate(v(0), v(1)),
        ),
        general_id: false,
        temporal: false,
        estimator: "bayesian.gcomp",
        truth: 2.0,
        // `linear_ate_data`: the treatment coefficient's sd `1 / sqrt(E[p (1 - p)]) = 2.31` with
        // `p = sigmoid(-.8 + z)`; declared 2.8; smallest grid point 250 rows: tolerance `.53`,
        // truth 2.
        unit_sd: 2.8,
    }
}

/// The Bayesian DAG average effect routed to `functional.effect` by selecting the general
/// identifier: the strata population on the complete DAG `z → x`, `z → y`, `x → y`. Every
/// law is Markov to a complete DAG, so the identified functional
/// `Σ_z P(z) E[y | x, z]` is the population interventional mean and the average effect of
/// `x` on `y` is the stratified difference 7/27.
fn ae_dag_functional_design() -> AeDesign {
    AeDesign {
        dgp: "admg_conditional_strata_population",
        base_n: AE_STRATA_N,
        data: ae_strata_data,
        structure: Structure::Dag { nodes: 3, edges: vec![(0, 1), (0, 2), (1, 2)] },
        query: antecedent_core::CausalQuery::AverageEffect(
            antecedent_core::AverageEffectQuery::with_levels(v(1), v(2), 0.0, 1.0),
        ),
        general_id: true,
        temporal: false,
        estimator: FUNCTIONAL,
        truth: ae_strata_truth(),
        // The same strata table and stratified difference as the conditional design: sd .89,
        // declared 1.1; smallest grid point 500 rows: tolerance `.148`, truth .259.
        unit_sd: 1.1,
    }
}

/// Measure `design` under `mode` on `variants`, scoring the effect's reported interval.
fn ae_measure(
    test: &'static str,
    family: u64,
    design: &AeDesign,
    mode: Mode,
    variants: &[Variant],
) {
    let interval = match (mode, design.temporal) {
        (Mode::Frequentist, true) => "circular_block_se",
        _ => mode.interval(),
    };
    measure_coordinate(
        &Coordinate {
            test,
            dgp: design.dgp,
            family,
            estimator: design.estimator,
            interval,
            variants,
        },
        Target::new(design.truth),
        design.unit_sd,
        |seed, (via, suite)| {
            let data = (design.data)(grid_rows(design.base_n), seed);
            let builder = design
                .structure
                .attach(Study::tabular(data), via)
                .query(design.query.clone())
                .inference(mode.inference())
                .refute(suite);
            let builder = if design.general_id {
                builder.identifier(antecedent::IdentifierId::GeneralId)
            } else {
                builder
            };
            builder.build().unwrap_or_else(|e| panic!("{test} {via:?} {suite:?}: {e}"))
        },
    );
}

/// The same coordinate where the support row reports no interval: the plug-in point only.
fn ae_point(test: &'static str, family: u64, design: &AeDesign, variants: &[Variant]) {
    measure_coordinate(
        &Coordinate {
            test,
            dgp: design.dgp,
            family,
            estimator: design.estimator,
            interval: "none",
            variants,
        },
        Target::new(design.truth),
        design.unit_sd,
        |seed, (via, suite)| {
            let data = (design.data)(grid_rows(design.base_n), seed);
            let builder = design
                .structure
                .attach(Study::tabular(data), via)
                .query(design.query.clone())
                .inference(InferenceMode::Frequentist)
                .refute(suite)
                .bootstrap_replicates(0);
            let builder = if design.general_id {
                builder.identifier(antecedent::IdentifierId::GeneralId)
            } else {
                builder
            };
            builder.build().unwrap_or_else(|e| panic!("{test} {via:?} {suite:?}: {e}"))
        },
    );
}

/// The ADMG front-door average effect, Frequentist bootstrap-SE interval, given graph.
#[doc = "antecedent-measurement-group 827 grid"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/explicit/Frequentist/cheap all_observed.mean cov.average_effect.admg.frequentist.bootstrap_se.l95.average_effect_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/explicit/Frequentist/cheap all_observed.mean.point_accuracy cov.average_effect.admg.frequentist.none.l95.average_effect_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/accepted/Frequentist/cheap all_observed.mean cov.average_effect.admg.frequentist.bootstrap_se.l95.average_effect_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/accepted/Frequentist/cheap all_observed.mean.point_accuracy cov.average_effect.admg.frequentist.none.l95.average_effect_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/graph_posterior/Frequentist/cheap all_observed.mean cov.average_effect.admg.frequentist.bootstrap_se.l95.average_effect_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/graph_posterior/Frequentist/cheap all_observed.mean.point_accuracy cov.average_effect.admg.frequentist.none.l95.average_effect_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/explicit/Frequentist/full all_observed.mean cov.average_effect.admg.frequentist.bootstrap_se.l95.average_effect_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/explicit/Frequentist/full all_observed.mean.point_accuracy cov.average_effect.admg.frequentist.none.l95.average_effect_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/accepted/Frequentist/full all_observed.mean cov.average_effect.admg.frequentist.bootstrap_se.l95.average_effect_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/accepted/Frequentist/full all_observed.mean.point_accuracy cov.average_effect.admg.frequentist.none.l95.average_effect_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/graph_posterior/Frequentist/full all_observed.mean cov.average_effect.admg.frequentist.bootstrap_se.l95.average_effect_admg_given_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/graph_posterior/Frequentist/full all_observed.mean.point_accuracy cov.average_effect.admg.frequentist.none.l95.average_effect_admg_given_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/accepted/Frequentist/none all_observed.mean cov.average_effect.admg.frequentist.bootstrap_se.l95.average_effect_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/accepted/Frequentist/none all_observed.mean.point_accuracy cov.average_effect.admg.frequentist.none.l95.average_effect_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn average_effect_admg_given_frequentist_coverage() {
    sharing_base(|| {
        {
            ae_measure(
                "average_effect_admg_given_frequentist_coverage",
                0xFE40_0000,
                &ae_frontdoor_design(false),
                Mode::Frequentist,
                &[
                    (Accepted, RefuteSuite::None),
                    (Explicit, RefuteSuite::Cheap),
                    (Accepted, RefuteSuite::Cheap),
                    (Explicit, RefuteSuite::Full),
                    (Accepted, RefuteSuite::Full),
                ],
            );
        }
        // The ADMG front-door average effect, Frequentist, one-atom ADMG graph posterior.
        {
            ae_measure(
                "average_effect_admg_given_frequentist_coverage",
                0xFE40_0000,
                &ae_frontdoor_design(false),
                Mode::Frequentist,
                &[(Posterior, RefuteSuite::Cheap), (Posterior, RefuteSuite::Full)],
            );
        }
    });
}

/// The ADMG front-door average effect, Bayesian, one-atom ADMG graph posterior.
#[doc = "antecedent-measurement-group 828 grid"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/explicit/Bayesian/cheap all_observed.mean cov.average_effect.admg.bayesian.posterior_quantile.l95.average_effect_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/explicit/Bayesian/cheap all_observed.mean.point_accuracy cov.average_effect.admg.bayesian.none.l95.average_effect_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/accepted/Bayesian/cheap all_observed.mean cov.average_effect.admg.bayesian.posterior_quantile.l95.average_effect_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/accepted/Bayesian/cheap all_observed.mean.point_accuracy cov.average_effect.admg.bayesian.none.l95.average_effect_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/graph_posterior/Bayesian/cheap all_observed.mean cov.average_effect.admg.bayesian.posterior_quantile.l95.average_effect_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/graph_posterior/Bayesian/cheap all_observed.mean.point_accuracy cov.average_effect.admg.bayesian.none.l95.average_effect_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/explicit/Bayesian/full all_observed.mean cov.average_effect.admg.bayesian.posterior_quantile.l95.average_effect_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/explicit/Bayesian/full all_observed.mean.point_accuracy cov.average_effect.admg.bayesian.none.l95.average_effect_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/accepted/Bayesian/full all_observed.mean cov.average_effect.admg.bayesian.posterior_quantile.l95.average_effect_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/accepted/Bayesian/full all_observed.mean.point_accuracy cov.average_effect.admg.bayesian.none.l95.average_effect_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/graph_posterior/Bayesian/full all_observed.mean cov.average_effect.admg.bayesian.posterior_quantile.l95.average_effect_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/graph_posterior/Bayesian/full all_observed.mean.point_accuracy cov.average_effect.admg.bayesian.none.l95.average_effect_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/accepted/Bayesian/none all_observed.mean cov.average_effect.admg.bayesian.posterior_quantile.l95.average_effect_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Admg/accepted/Bayesian/none all_observed.mean.point_accuracy cov.average_effect.admg.bayesian.none.l95.average_effect_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn average_effect_admg_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        {
            ae_measure(
                "average_effect_admg_graph_posterior_bayesian_coverage",
                0xFE40_0003,
                &ae_frontdoor_design(false),
                Mode::Bayesian,
                &[(Posterior, RefuteSuite::Cheap), (Posterior, RefuteSuite::Full)],
            );
        }
        // The ADMG front-door average effect, Bayesian-bootstrap posterior, given graph.
        {
            ae_measure(
                "average_effect_admg_graph_posterior_bayesian_coverage",
                0xFE40_0003,
                &ae_frontdoor_design(false),
                Mode::Bayesian,
                &[
                    (Accepted, RefuteSuite::None),
                    (Explicit, RefuteSuite::Cheap),
                    (Accepted, RefuteSuite::Cheap),
                    (Explicit, RefuteSuite::Full),
                    (Accepted, RefuteSuite::Full),
                ],
            );
        }
    });
}

/// The Bayesian DAG average effect under `bayesian.gcomp` (the default estimator).
#[doc = "antecedent-measurement-group 829 grid"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/explicit/Bayesian/cheap all_observed.mean cov.average_effect.dag.bayesian.posterior_quantile.l95.average_effect_dag_given_bayesian_bayesian_gcomp_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/explicit/Bayesian/cheap all_observed.mean.point_accuracy cov.average_effect.dag.bayesian.none.l95.average_effect_dag_given_bayesian_bayesian_gcomp_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/accepted/Bayesian/cheap all_observed.mean cov.average_effect.dag.bayesian.posterior_quantile.l95.average_effect_dag_given_bayesian_bayesian_gcomp_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/accepted/Bayesian/cheap all_observed.mean.point_accuracy cov.average_effect.dag.bayesian.none.l95.average_effect_dag_given_bayesian_bayesian_gcomp_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/explicit/Bayesian/full all_observed.mean cov.average_effect.dag.bayesian.posterior_quantile.l95.average_effect_dag_given_bayesian_bayesian_gcomp_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/explicit/Bayesian/full all_observed.mean.point_accuracy cov.average_effect.dag.bayesian.none.l95.average_effect_dag_given_bayesian_bayesian_gcomp_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/accepted/Bayesian/full all_observed.mean cov.average_effect.dag.bayesian.posterior_quantile.l95.average_effect_dag_given_bayesian_bayesian_gcomp_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/accepted/Bayesian/full all_observed.mean.point_accuracy cov.average_effect.dag.bayesian.none.l95.average_effect_dag_given_bayesian_bayesian_gcomp_coverage.v2_validation_full.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn average_effect_dag_given_bayesian_bayesian_gcomp_coverage() {
    ae_measure(
        "average_effect_dag_given_bayesian_bayesian_gcomp_coverage",
        0xFE40_0004,
        &ae_dag_gcomp_design(),
        Mode::Bayesian,
        &[
            (Explicit, RefuteSuite::Cheap),
            (Accepted, RefuteSuite::Cheap),
            (Explicit, RefuteSuite::Full),
            (Accepted, RefuteSuite::Full),
        ],
    );
}

/// The Bayesian DAG average effect under `functional.effect` (general identifier).
#[doc = "antecedent-measurement-group 830 grid"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/explicit/Bayesian/cheap all_observed.mean cov.average_effect.dag.bayesian.posterior_quantile.l95.average_effect_dag_given_bayesian_functional_effect_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/explicit/Bayesian/cheap all_observed.mean.point_accuracy cov.average_effect.dag.bayesian.none.l95.average_effect_dag_given_bayesian_functional_effect_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/accepted/Bayesian/cheap all_observed.mean cov.average_effect.dag.bayesian.posterior_quantile.l95.average_effect_dag_given_bayesian_functional_effect_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/accepted/Bayesian/cheap all_observed.mean.point_accuracy cov.average_effect.dag.bayesian.none.l95.average_effect_dag_given_bayesian_functional_effect_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/explicit/Bayesian/full all_observed.mean cov.average_effect.dag.bayesian.posterior_quantile.l95.average_effect_dag_given_bayesian_functional_effect_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/explicit/Bayesian/full all_observed.mean.point_accuracy cov.average_effect.dag.bayesian.none.l95.average_effect_dag_given_bayesian_functional_effect_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/accepted/Bayesian/full all_observed.mean cov.average_effect.dag.bayesian.posterior_quantile.l95.average_effect_dag_given_bayesian_functional_effect_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/Dag/accepted/Bayesian/full all_observed.mean.point_accuracy cov.average_effect.dag.bayesian.none.l95.average_effect_dag_given_bayesian_functional_effect_coverage.v2_validation_full.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn average_effect_dag_given_bayesian_functional_effect_coverage() {
    ae_measure(
        "average_effect_dag_given_bayesian_functional_effect_coverage",
        0xFE40_0005,
        &ae_dag_functional_design(),
        Mode::Bayesian,
        &[
            (Explicit, RefuteSuite::Cheap),
            (Accepted, RefuteSuite::Cheap),
            (Explicit, RefuteSuite::Full),
            (Accepted, RefuteSuite::Full),
        ],
    );
}

/// The front-door average effect on the contemporaneous `TemporalAdmg`, Frequentist
/// circular row-block bootstrap-SE interval, given graph.
#[doc = "antecedent-measurement-group 831 grid"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean cov.average_effect.temporal_admg.frequentist.circular_block_se.l95.average_effect_temporal_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.point_accuracy cov.average_effect.temporal_admg.frequentist.none.l95.average_effect_temporal_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean cov.average_effect.temporal_admg.frequentist.circular_block_se.l95.average_effect_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.point_accuracy cov.average_effect.temporal_admg.frequentist.none.l95.average_effect_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/explicit/Frequentist/full all_observed.mean cov.average_effect.temporal_admg.frequentist.circular_block_se.l95.average_effect_temporal_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/explicit/Frequentist/full all_observed.mean.point_accuracy cov.average_effect.temporal_admg.frequentist.none.l95.average_effect_temporal_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/accepted/Frequentist/full all_observed.mean cov.average_effect.temporal_admg.frequentist.circular_block_se.l95.average_effect_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/accepted/Frequentist/full all_observed.mean.point_accuracy cov.average_effect.temporal_admg.frequentist.none.l95.average_effect_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/explicit/Frequentist/none all_observed.mean cov.average_effect.temporal_admg.frequentist.circular_block_se.l95.average_effect_temporal_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/explicit/Frequentist/none all_observed.mean.point_accuracy cov.average_effect.temporal_admg.frequentist.none.l95.average_effect_temporal_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/accepted/Frequentist/none all_observed.mean cov.average_effect.temporal_admg.frequentist.circular_block_se.l95.average_effect_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/accepted/Frequentist/none all_observed.mean.point_accuracy cov.average_effect.temporal_admg.frequentist.none.l95.average_effect_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn average_effect_temporal_admg_given_frequentist_coverage() {
    sharing_base(|| {
        ae_measure(
            "average_effect_temporal_admg_given_frequentist_coverage",
            0xFE40_0006,
            &ae_frontdoor_design(true),
            Mode::Frequentist,
            &[
                (Explicit, RefuteSuite::None),
                (Accepted, RefuteSuite::None),
                (Explicit, RefuteSuite::Cheap),
                (Accepted, RefuteSuite::Cheap),
                (Explicit, RefuteSuite::Full),
                (Accepted, RefuteSuite::Full),
            ],
        );
    });
}

#[doc = "antecedent-measurement-group 2482 grid"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean cov.average_effect.temporal_admg.frequentist.circular_block_se.l95.average_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.point_accuracy cov.average_effect.temporal_admg.frequentist.none.l95.average_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean cov.average_effect.temporal_admg.frequentist.circular_block_se.l95.average_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.point_accuracy cov.average_effect.temporal_admg.frequentist.none.l95.average_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean cov.average_effect.temporal_admg.frequentist.circular_block_se.l95.average_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.point_accuracy cov.average_effect.temporal_admg.frequentist.none.l95.average_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn average_effect_temporal_admg_graph_posterior_frequentist_coverage() {
    sharing_base(|| {
        // The front-door average effect, Frequentist, one-atom `TemporalAdmg` graph posterior.
        {
            ae_measure(
                "average_effect_temporal_admg_graph_posterior_frequentist_coverage",
                0xFE40_0400,
                &ae_frontdoor_design(true),
                Mode::Frequentist,
                &[
                    (Posterior, RefuteSuite::None),
                    (Posterior, RefuteSuite::Cheap),
                    (Posterior, RefuteSuite::Full),
                ],
            );
        }
    });
}

/// The front-door average effect on the contemporaneous `TemporalAdmg`, block Bayesian
/// bootstrap posterior, given graph.
#[doc = "antecedent-measurement-group 832 grid"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean cov.average_effect.temporal_admg.bayesian.posterior_quantile.l95.average_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.point_accuracy cov.average_effect.temporal_admg.bayesian.none.l95.average_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean cov.average_effect.temporal_admg.bayesian.posterior_quantile.l95.average_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.point_accuracy cov.average_effect.temporal_admg.bayesian.none.l95.average_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/explicit/Bayesian/full all_observed.mean cov.average_effect.temporal_admg.bayesian.posterior_quantile.l95.average_effect_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/explicit/Bayesian/full all_observed.mean.point_accuracy cov.average_effect.temporal_admg.bayesian.none.l95.average_effect_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/accepted/Bayesian/full all_observed.mean cov.average_effect.temporal_admg.bayesian.posterior_quantile.l95.average_effect_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/accepted/Bayesian/full all_observed.mean.point_accuracy cov.average_effect.temporal_admg.bayesian.none.l95.average_effect_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/explicit/Bayesian/none all_observed.mean cov.average_effect.temporal_admg.bayesian.posterior_quantile.l95.average_effect_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/explicit/Bayesian/none all_observed.mean.point_accuracy cov.average_effect.temporal_admg.bayesian.none.l95.average_effect_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/accepted/Bayesian/none all_observed.mean cov.average_effect.temporal_admg.bayesian.posterior_quantile.l95.average_effect_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/accepted/Bayesian/none all_observed.mean.point_accuracy cov.average_effect.temporal_admg.bayesian.none.l95.average_effect_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn average_effect_temporal_admg_given_bayesian_coverage() {
    sharing_base(|| {
        ae_measure(
            "average_effect_temporal_admg_given_bayesian_coverage",
            0xFE40_0008,
            &ae_frontdoor_design(true),
            Mode::Bayesian,
            &[
                (Explicit, RefuteSuite::None),
                (Accepted, RefuteSuite::None),
                (Explicit, RefuteSuite::Cheap),
                (Accepted, RefuteSuite::Cheap),
                (Explicit, RefuteSuite::Full),
                (Accepted, RefuteSuite::Full),
            ],
        );
    });
}

#[doc = "antecedent-measurement-group 2483 grid"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean cov.average_effect.temporal_admg.bayesian.posterior_quantile.l95.average_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.point_accuracy cov.average_effect.temporal_admg.bayesian.none.l95.average_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean cov.average_effect.temporal_admg.bayesian.posterior_quantile.l95.average_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.point_accuracy cov.average_effect.temporal_admg.bayesian.none.l95.average_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean cov.average_effect.temporal_admg.bayesian.posterior_quantile.l95.average_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:AverageEffect/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.point_accuracy cov.average_effect.temporal_admg.bayesian.none.l95.average_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn average_effect_temporal_admg_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        // The front-door average effect, Bayesian, one-atom `TemporalAdmg` graph posterior.
        {
            ae_measure(
                "average_effect_temporal_admg_graph_posterior_bayesian_coverage",
                0xFE40_0401,
                &ae_frontdoor_design(true),
                Mode::Bayesian,
                &[
                    (Posterior, RefuteSuite::None),
                    (Posterior, RefuteSuite::Cheap),
                    (Posterior, RefuteSuite::Full),
                ],
            );
        }
    });
}

/// The modifier-averaged conditional effect on the bow ADMG, Frequentist bootstrap-SE
/// interval, given graph.
#[doc = "antecedent-measurement-group 833 grid"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/explicit/Frequentist/none all_observed.mean cov.conditional_effect.admg.frequentist.bootstrap_se.l95.conditional_effect_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/explicit/Frequentist/none all_observed.mean.point_accuracy cov.conditional_effect.admg.frequentist.none.l95.conditional_effect_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/accepted/Frequentist/none all_observed.mean cov.conditional_effect.admg.frequentist.bootstrap_se.l95.conditional_effect_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/accepted/Frequentist/none all_observed.mean.point_accuracy cov.conditional_effect.admg.frequentist.none.l95.conditional_effect_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn conditional_effect_admg_given_frequentist_coverage() {
    ae_measure(
        "conditional_effect_admg_given_frequentist_coverage",
        0xFE40_000A,
        &ae_conditional_design(false, false),
        Mode::Frequentist,
        &[(Explicit, RefuteSuite::None), (Accepted, RefuteSuite::None)],
    );
}

/// Frequentist conditional-effect cells whose support row reports no interval.
/// Those rows are staged, so a development build records the point the release build refuses.
#[doc = "antecedent-measurement-group 1912 grid"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/explicit/Frequentist/cheap all_observed.mean.point_accuracy cov.conditional_effect.admg.frequentist.none.l95.conditional_effect_admg_given_frequentist_point.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/explicit/Frequentist/full all_observed.mean.point_accuracy cov.conditional_effect.admg.frequentist.none.l95.conditional_effect_admg_given_frequentist_point.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/accepted/Frequentist/cheap all_observed.mean.point_accuracy cov.conditional_effect.admg.frequentist.none.l95.conditional_effect_admg_given_frequentist_point.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/accepted/Frequentist/full all_observed.mean.point_accuracy cov.conditional_effect.admg.frequentist.none.l95.conditional_effect_admg_given_frequentist_point.v2_validation_full.v2_structure_accepted"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn conditional_effect_admg_given_frequentist_point() {
    ae_point(
        "conditional_effect_admg_given_frequentist_point",
        0xFE40_0014,
        &ae_conditional_design(false, false),
        &[
            (Explicit, RefuteSuite::Cheap),
            (Explicit, RefuteSuite::Full),
            (Accepted, RefuteSuite::Cheap),
            (Accepted, RefuteSuite::Full),
        ],
    );
}

#[doc = "antecedent-measurement-group 1913 grid"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/graph_posterior/Frequentist/none all_observed.mean.point_accuracy cov.conditional_effect.admg.frequentist.none.l95.conditional_effect_admg_graph_posterior_frequentist_point.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/graph_posterior/Frequentist/cheap all_observed.mean.point_accuracy cov.conditional_effect.admg.frequentist.none.l95.conditional_effect_admg_graph_posterior_frequentist_point.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/graph_posterior/Frequentist/full all_observed.mean.point_accuracy cov.conditional_effect.admg.frequentist.none.l95.conditional_effect_admg_graph_posterior_frequentist_point.v2_validation_full.v2_structure_graph_posterior"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn conditional_effect_admg_graph_posterior_frequentist_point() {
    ae_point(
        "conditional_effect_admg_graph_posterior_frequentist_point",
        0xFE40_0015,
        &ae_conditional_design(false, true),
        &[
            (Posterior, RefuteSuite::None),
            (Posterior, RefuteSuite::Cheap),
            (Posterior, RefuteSuite::Full),
        ],
    );
}

#[doc = "antecedent-measurement-group 1914 grid"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/explicit/Frequentist/none all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.frequentist.none.l95.conditional_effect_temporal_admg_given_frequentist_point.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/accepted/Frequentist/none all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.frequentist.none.l95.conditional_effect_temporal_admg_given_frequentist_point.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.frequentist.none.l95.conditional_effect_temporal_admg_given_frequentist_point.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.frequentist.none.l95.conditional_effect_temporal_admg_given_frequentist_point.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/explicit/Frequentist/full all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.frequentist.none.l95.conditional_effect_temporal_admg_given_frequentist_point.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/accepted/Frequentist/full all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.frequentist.none.l95.conditional_effect_temporal_admg_given_frequentist_point.v2_validation_full.v2_structure_accepted"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn conditional_effect_temporal_admg_given_frequentist_point() {
    ae_point(
        "conditional_effect_temporal_admg_given_frequentist_point",
        0xFE40_0016,
        &ae_conditional_design(true, false),
        &[
            (Explicit, RefuteSuite::None),
            (Accepted, RefuteSuite::None),
            (Explicit, RefuteSuite::Cheap),
            (Accepted, RefuteSuite::Cheap),
            (Explicit, RefuteSuite::Full),
            (Accepted, RefuteSuite::Full),
        ],
    );
}

#[doc = "antecedent-measurement-group 1915 grid"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.frequentist.none.l95.conditional_effect_temporal_admg_graph_posterior_frequentist_point.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.frequentist.none.l95.conditional_effect_temporal_admg_graph_posterior_frequentist_point.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.frequentist.none.l95.conditional_effect_temporal_admg_graph_posterior_frequentist_point.v2_validation_full.v2_structure_graph_posterior"]
#[cfg(feature = "development")]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn conditional_effect_temporal_admg_graph_posterior_frequentist_point() {
    ae_point(
        "conditional_effect_temporal_admg_graph_posterior_frequentist_point",
        0xFE40_0017,
        &ae_conditional_design(true, true),
        &[
            (Posterior, RefuteSuite::None),
            (Posterior, RefuteSuite::Cheap),
            (Posterior, RefuteSuite::Full),
        ],
    );
}

/// The modifier-averaged conditional effect on the bow ADMG, Bayesian, given graph.
#[doc = "antecedent-measurement-group 834 grid"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/explicit/Bayesian/cheap all_observed.mean cov.conditional_effect.admg.bayesian.posterior_quantile.l95.conditional_effect_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/explicit/Bayesian/cheap all_observed.mean.point_accuracy cov.conditional_effect.admg.bayesian.none.l95.conditional_effect_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/accepted/Bayesian/cheap all_observed.mean cov.conditional_effect.admg.bayesian.posterior_quantile.l95.conditional_effect_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/accepted/Bayesian/cheap all_observed.mean.point_accuracy cov.conditional_effect.admg.bayesian.none.l95.conditional_effect_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/explicit/Bayesian/full all_observed.mean cov.conditional_effect.admg.bayesian.posterior_quantile.l95.conditional_effect_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/explicit/Bayesian/full all_observed.mean.point_accuracy cov.conditional_effect.admg.bayesian.none.l95.conditional_effect_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/accepted/Bayesian/full all_observed.mean cov.conditional_effect.admg.bayesian.posterior_quantile.l95.conditional_effect_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/accepted/Bayesian/full all_observed.mean.point_accuracy cov.conditional_effect.admg.bayesian.none.l95.conditional_effect_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/explicit/Bayesian/none all_observed.mean cov.conditional_effect.admg.bayesian.posterior_quantile.l95.conditional_effect_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/explicit/Bayesian/none all_observed.mean.point_accuracy cov.conditional_effect.admg.bayesian.none.l95.conditional_effect_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/accepted/Bayesian/none all_observed.mean cov.conditional_effect.admg.bayesian.posterior_quantile.l95.conditional_effect_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/accepted/Bayesian/none all_observed.mean.point_accuracy cov.conditional_effect.admg.bayesian.none.l95.conditional_effect_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn conditional_effect_admg_given_bayesian_coverage() {
    ae_measure(
        "conditional_effect_admg_given_bayesian_coverage",
        0xFE40_000B,
        &ae_conditional_design(false, false),
        Mode::Bayesian,
        &[
            (Explicit, RefuteSuite::None),
            (Accepted, RefuteSuite::None),
            (Explicit, RefuteSuite::Cheap),
            (Accepted, RefuteSuite::Cheap),
            (Explicit, RefuteSuite::Full),
            (Accepted, RefuteSuite::Full),
        ],
    );
}

/// The modifier-averaged conditional effect, Bayesian, one-atom ADMG graph posterior.
#[doc = "antecedent-measurement-group 835 grid"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/graph_posterior/Bayesian/cheap all_observed.mean cov.conditional_effect.admg.bayesian.posterior_quantile.l95.conditional_effect_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/graph_posterior/Bayesian/cheap all_observed.mean.point_accuracy cov.conditional_effect.admg.bayesian.none.l95.conditional_effect_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/graph_posterior/Bayesian/full all_observed.mean cov.conditional_effect.admg.bayesian.posterior_quantile.l95.conditional_effect_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/graph_posterior/Bayesian/full all_observed.mean.point_accuracy cov.conditional_effect.admg.bayesian.none.l95.conditional_effect_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/graph_posterior/Bayesian/none all_observed.mean cov.conditional_effect.admg.bayesian.posterior_quantile.l95.conditional_effect_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/Admg/graph_posterior/Bayesian/none all_observed.mean.point_accuracy cov.conditional_effect.admg.bayesian.none.l95.conditional_effect_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean cov.conditional_effect.temporal_admg.bayesian.posterior_quantile.l95.conditional_effect_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.bayesian.none.l95.conditional_effect_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean cov.conditional_effect.temporal_admg.bayesian.posterior_quantile.l95.conditional_effect_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.bayesian.none.l95.conditional_effect_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean cov.conditional_effect.temporal_admg.bayesian.posterior_quantile.l95.conditional_effect_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.bayesian.none.l95.conditional_effect_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn conditional_effect_admg_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        {
            ae_measure(
                "conditional_effect_admg_graph_posterior_bayesian_coverage",
                0xFE40_000C,
                &ae_conditional_design(false, true),
                Mode::Bayesian,
                &[
                    (Posterior, RefuteSuite::None),
                    (Posterior, RefuteSuite::Cheap),
                    (Posterior, RefuteSuite::Full),
                ],
            );
        }
        // The modifier-averaged conditional effect, Bayesian, one-atom `TemporalAdmg` graph
        // posterior.
        {
            ae_measure(
                "conditional_effect_admg_graph_posterior_bayesian_coverage",
                0xFE40_000C,
                &ae_conditional_design(true, true),
                Mode::Bayesian,
                &[
                    (Posterior, RefuteSuite::None),
                    (Posterior, RefuteSuite::Cheap),
                    (Posterior, RefuteSuite::Full),
                ],
            );
        }
    });
}

/// The modifier-averaged conditional effect on the contemporaneous `TemporalAdmg` of the
/// bow ADMG, block Bayesian bootstrap posterior, given graph.
#[doc = "antecedent-measurement-group 836 grid"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean cov.conditional_effect.temporal_admg.bayesian.posterior_quantile.l95.conditional_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.bayesian.none.l95.conditional_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean cov.conditional_effect.temporal_admg.bayesian.posterior_quantile.l95.conditional_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.bayesian.none.l95.conditional_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/explicit/Bayesian/full all_observed.mean cov.conditional_effect.temporal_admg.bayesian.posterior_quantile.l95.conditional_effect_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/explicit/Bayesian/full all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.bayesian.none.l95.conditional_effect_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/accepted/Bayesian/full all_observed.mean cov.conditional_effect.temporal_admg.bayesian.posterior_quantile.l95.conditional_effect_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/accepted/Bayesian/full all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.bayesian.none.l95.conditional_effect_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/explicit/Bayesian/none all_observed.mean cov.conditional_effect.temporal_admg.bayesian.posterior_quantile.l95.conditional_effect_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/explicit/Bayesian/none all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.bayesian.none.l95.conditional_effect_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/accepted/Bayesian/none all_observed.mean cov.conditional_effect.temporal_admg.bayesian.posterior_quantile.l95.conditional_effect_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:ConditionalEffect/TemporalAdmg/accepted/Bayesian/none all_observed.mean.point_accuracy cov.conditional_effect.temporal_admg.bayesian.none.l95.conditional_effect_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn conditional_effect_temporal_admg_given_bayesian_coverage() {
    ae_measure(
        "conditional_effect_temporal_admg_given_bayesian_coverage",
        0xFE40_000D,
        &ae_conditional_design(true, false),
        Mode::Bayesian,
        &[
            (Explicit, RefuteSuite::None),
            (Accepted, RefuteSuite::None),
            (Explicit, RefuteSuite::Cheap),
            (Accepted, RefuteSuite::Cheap),
            (Explicit, RefuteSuite::Full),
            (Accepted, RefuteSuite::Full),
        ],
    );
}

// ---- response: InterventionResponse and ResponseCurve on Admg and TemporalAdmg
//
// The intervention level `E[Y | do(T = t)]` and the mean curve over a grid of levels, on a
// given ADMG (explicit or accepted), its contemporaneous `TemporalAdmg` lift over the same
// table, and a one-atom graph posterior of either kind.
//
// A given mixed graph routes by its edges (`compile_logical_mixed_admg_response`): a graph
// with a bidirected edge is identified by the general ID algorithm and evaluated by the
// `functional.effect` plug-in; a graph with none is the DAG of its directed edges and takes
// the static response estimator (`response.intervention_gcomp` for a Frequentist level,
// `response.kennedy_dr` for a Frequentist curve, `response.bayesian` under Bayesian
// inference). Each of the two routes is measured on its own law:
//
// * [`rs_frontdoor_mean`]: the front-door table of
//   `assurance/verification/conformance/estimate/admg_frontdoor_functional` (`T -> M -> Y`, `T <-> Y`), sampled as an
//   exact finite population. Its front-door levels are `E[Y | do(T = 0)] = 0.314` and
//   `E[Y | do(T = 1)] = 0.596`.
// * [`rs_adjustable_data`]: `z -> t -> y` with no bidirected edge, linear in `t`, with
//   `E[Y | do(T = a)] = 1 + 2a`.
//
// Intervals (`StudyResult::primary_interval_binding`):
//
// * a Frequentist `functional.effect` level or curve publishes `value ± z·se` from the
//   plug-in bootstrap SE of every grid level (support diagnostic `response.bootstrap_se`,
//   reported `bootstrap_se`). A Response query resamples only when a replicate count is
//   requested (`omitted_bootstrap_resamples`), so these executions request the default
//   count, [`StudyBuilder::OMITTED_BOOTSTRAP`]. The 0.90 interval is the same construction
//   formed from the published value and the SE the published half-width states;
// * a Bayesian `functional.effect` level or curve publishes the `q025`/`q975` summaries of
//   each level's Bayesian-bootstrap draws (`posterior_quantile`). A level's draws are on the
//   result. Score the ADMG curve directly at its published level. The contemporaneous
//   TemporalAdmg study also checks a second level when its single-dose draws reproduce
//   the reported band;
// * `response.intervention_gcomp` publishes an analytic `± z·se` scalar, `response.bayesian`
//   retains the draws behind its credible interval or band, and the `response.kennedy_dr`
//   analytic band is refitted on the same data and seed at the 0.90 level, which changes only
//   the interval quantile.

/// Base sample size of the front-door designs. The rarest table cell has mass
/// `24 / 1000`, so at the smallest grid point (700 rows) every one of the eight cells is
/// present with probability above `1 - 8·0.976^700 ≈ 1 - 3.3e-7`.
const RS_FRONTDOOR_N: usize = 1400;

/// Base sample size of the adjustment-identified designs.
const RS_ADJUSTABLE_N: usize = 500;

/// The level of every `InterventionResponse` design: `do(T = 1)`.
const RS_LEVEL: f64 = 1.0;

/// The front-door curve's grid: the two treatment levels of the binary table.
const RS_FRONTDOOR_GRID: [f64; 2] = [0.0, 1.0];

/// The adjustment-identified curve's grid.
const RS_ADJUSTABLE_GRID: [f64; 3] = [-1.0, 0.0, 1.0];

/// The law a design samples, which also fixes the estimator its graph routes to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RsLaw {
    /// The front-door table on `T -> M -> Y`, `T <-> Y`: general ID, `functional.effect`.
    FrontDoor,
    /// [`rs_adjustable_data`] on `z -> t -> y`: adjustment, the static response estimator.
    Adjustable,
}

/// The graph class a design is given as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RsClass {
    Admg,
    /// The contemporaneous `TemporalAdmg` lift of the same ADMG over the same table.
    TemporalAdmg,
}

/// The response functional of a design.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RsQuery {
    /// `InterventionResponse` at [`RS_LEVEL`].
    Level,
    /// `MeanCurve` over the law's grid.
    Curve,
}

/// Everything one coordinate executes and scores.
struct RsSpec {
    law: RsLaw,
    query: RsQuery,
    dgp: &'static str,
    base_n: usize,
    /// The front-door population; `None` for [`RsLaw::Adjustable`].
    population: Option<Population>,
    structure: Structure,
    treatment: u32,
    outcome: u32,
    /// The grid of a curve, or the single level of an `InterventionResponse`.
    grid: Vec<f64>,
    targets: Vec<Target>,
    estimator: &'static str,
    interval: &'static str,
    /// The `sqrt(n)`-scale sd of the published points (the largest over the grid), with a
    /// margin of 20-30%.
    unit_sd: f64,
}

impl RsSpec {
    /// The replicate's rows at this run's grid point.
    fn sample(&self, seed: u64) -> TabularData {
        let n = grid_rows(self.base_n);
        match &self.population {
            Some(population) => population.sample(n, seed),
            None => rs_adjustable_data(n, seed),
        }
    }
}

// ------------------------------------------------------------------- the laws

fn rs_frontdoor_pin() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/admg_frontdoor_functional/expected.json"
    ))
    .unwrap()
}

/// The fixture's ADMG over the population's columns.
fn rs_frontdoor_graph(pin: &Value, population: &Population) -> Admg {
    let mut graph = Admg::with_variables(u32::try_from(population.names.len()).unwrap());
    let node = |name: &Value| d(population.index(name.as_str().unwrap()));
    for edge in pin["graph"]["directed_edges"].as_array().unwrap() {
        graph.insert_directed(node(&edge[0]), node(&edge[1])).unwrap();
    }
    for edge in pin["graph"]["bidirected_edges"].as_array().unwrap() {
        graph.insert_bidirected(node(&edge[0]), node(&edge[1])).unwrap();
    }
    graph
}

/// The front-door level `E[Y | do(T = level)] = Σ_m P(m | level) Σ_t' P(t') P(Y = 1 | t', m)`
/// of the enumerated table, from its counts.
///
/// The table has `P(T = 1) = 0.3`, `P(M = 1 | T = 0) = 0.2`, `P(M = 1 | T = 1) = 0.8`, and
/// `P(Y = 1 | T, M)` of `0.1, 0.5` at `M = 0` and `0.6, 0.9` at `M = 1` (for `T = 0, 1`), so
/// `g(0) = 0.7·0.1 + 0.3·0.5 = 0.22`, `g(1) = 0.7·0.6 + 0.3·0.9 = 0.69` and
/// `E[Y | do(T = 0)] = 0.8·0.22 + 0.2·0.69 = 0.314`,
/// `E[Y | do(T = 1)] = 0.2·0.22 + 0.8·0.69 = 0.596`. A replicate samples the table's rows, so
/// these are the population values of the functional the plug-in evaluates.
fn rs_frontdoor_mean(pin: &Value, level: f64) -> f64 {
    let mut count = [[[0.0_f64; 2]; 2]; 2];
    for cell in pin["contingency_table"].as_array().unwrap() {
        let at = |name: &str| cell[name].as_f64().unwrap() as usize;
        count[at("t")][at("m")][at("y")] += cell["count"].as_f64().unwrap();
    }
    let total: f64 = count.iter().flatten().flatten().sum();
    let arm = |t: usize| count[t].iter().flatten().sum::<f64>();
    let stratum = |t: usize, m: usize| count[t][m][0] + count[t][m][1];
    let level = level as usize;
    (0..2)
        .map(|m| {
            let inner: f64 = (0..2).map(|t| arm(t) / total * count[t][m][1] / stratum(t, m)).sum();
            stratum(level, m) / arm(level) * inner
        })
        .sum()
}

/// `[E[Y | do(T = 0)], E[Y | do(T = 1)]]` of the front-door table, checked against both
/// fixtures that state them: the contrast is `admg_frontdoor_functional`'s `expected_ate`
/// 0.282 and the levels are `response_curve_posterior_refuter_states`'s front-door curve.
fn rs_frontdoor_truths(pin: &Value) -> [f64; 2] {
    let truths = RS_FRONTDOOR_GRID.map(|level| rs_frontdoor_mean(pin, level));
    let ate = pin["frequentist"]["expected_ate"].as_f64().unwrap();
    assert!((truths[1] - truths[0] - ate).abs() < 1e-12, "front-door contrast {truths:?}");
    let states: Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/response_curve_posterior_refuter_states/expected.json"
    ))
    .unwrap();
    let closed = &states["closed_form"];
    for (j, truth) in truths.iter().enumerate() {
        assert_eq!(
            closed["grid"][j].as_f64().map(f64::to_bits),
            Some(RS_FRONTDOOR_GRID[j].to_bits()),
            "fixture grid"
        );
        let stated = closed["frontdoor_curve"][j].as_f64().unwrap();
        assert!((truth - stated).abs() < 1e-12, "front-door level {j}: {truth} vs {stated}");
    }
    truths
}

/// Columns `t`(0), `y`(1), `z`(2): `z ~ N(0,1)`, `t = 0.6 z + 0.8 e`, `y = 1 + 2t + e`.
///
/// `z` causes the treatment only, so the empty set and `{z}` are both valid adjustment sets
/// and the outcome does not depend on `z` given `t`: `E[Y | do(T = a)] = 1 + 2a` under either,
/// and a response that holds the empirical law of `z` fixed targets the same value.
fn rs_adjustable_data(n: usize, seed: u64) -> TabularData {
    let mut g = common::measurement::gaussian(seed);
    let (mut t, mut y, mut z) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = g();
        t[i] = 0.6 * z[i] + 0.8 * g();
        y[i] = 1.0 + 2.0 * t[i] + g();
    }
    TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())])
        .unwrap()
}

/// `E[Y | do(T = a)]` of [`rs_adjustable_data`].
fn rs_adjustable_mean(a: f64) -> f64 {
    1.0 + 2.0 * a
}

/// `z -> t`, `t -> y` over [`rs_adjustable_data`]'s columns: no bidirected edge.
fn rs_adjustable_admg() -> Admg {
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(d(2), d(0)).unwrap();
    graph.insert_directed(d(0), d(1)).unwrap();
    graph
}

fn rs_spec(law: RsLaw, class: RsClass, query: RsQuery, mode: Mode) -> RsSpec {
    let lift = |graph: Admg| match class {
        RsClass::Admg => Structure::Admg(graph),
        RsClass::TemporalAdmg => Structure::ContemporaneousAdmg(graph),
    };
    let labelled = |grid: &[f64], truth: &dyn Fn(usize, f64) -> f64| -> Vec<Target> {
        grid.iter()
            .enumerate()
            .map(|(j, &a)| Target::labelled(format!("t={a}"), truth(j, a)))
            .collect()
    };
    match law {
        RsLaw::FrontDoor => {
            let pin = rs_frontdoor_pin();
            let population = Population::from_contingency(&pin);
            let graph = rs_frontdoor_graph(&pin, &population);
            let truths = rs_frontdoor_truths(&pin);
            let (grid, targets) = match query {
                RsQuery::Level => {
                    (vec![RS_LEVEL], Target::scalar(rs_frontdoor_mean(&pin, RS_LEVEL)))
                }
                RsQuery::Curve => {
                    (RS_FRONTDOOR_GRID.to_vec(), labelled(&RS_FRONTDOOR_GRID, &|j, _| truths[j]))
                }
            };
            RsSpec {
                law,
                query,
                dgp: "admg_frontdoor_functional",
                base_n: RS_FRONTDOOR_N,
                treatment: population.index("t"),
                outcome: population.index("y"),
                population: Some(population),
                structure: lift(graph),
                grid,
                targets,
                estimator: FUNCTIONAL,
                interval: mode.interval(),
                // Delta method on the 8 cell masses of the front-door levels: sd .64
                // (`do(T = 0)`, truth .314) and .85 (`do(T = 1)`, truth .596); declared 1.0;
                // smallest grid point 700 rows: tolerance `3 / 26.5 = .113`.
                unit_sd: 1.0,
            }
        }
        RsLaw::Adjustable => {
            let (grid, targets) = match query {
                RsQuery::Level => (vec![RS_LEVEL], Target::scalar(rs_adjustable_mean(RS_LEVEL))),
                RsQuery::Curve => (
                    RS_ADJUSTABLE_GRID.to_vec(),
                    labelled(&RS_ADJUSTABLE_GRID, &|_, a| rs_adjustable_mean(a)),
                ),
            };
            let (estimator, interval) = match (query, mode) {
                (_, Mode::Bayesian) => ("response.bayesian", "posterior_quantile"),
                (RsQuery::Level, Mode::Frequentist) => {
                    ("response.intervention_gcomp", "analytic_se")
                }
                (RsQuery::Curve, Mode::Frequentist) => ("response.kennedy_dr", "analytic_se"),
            };
            RsSpec {
                law,
                query,
                dgp: "adjustable_admg_data",
                base_n: RS_ADJUSTABLE_N,
                population: None,
                structure: lift(rs_adjustable_admg()),
                treatment: 0,
                outcome: 1,
                grid,
                targets,
                estimator,
                interval,
                // `rs_adjustable_data`: `y = 1 + 2t + e`, `sd(t) = 1`, `t | z` has sd .8,
                // smallest grid point 250 rows. A level or a linear (Bayesian) curve's fitted
                // line at dose `a` has sd `sqrt(1 + a^2 / var(t | adjusted))` at most
                // `sqrt(1 + 1 / .64) = 1.6`: declared 1.8, tolerance `3 * 1.8 / 15.8 = .34`
                // (truths 3, or -1, 1, 3). The frequentist Kennedy curve's pseudo-outcome
                // weights `p(a) / pi(a | z)` have second moment 4.4 at `a = +-1` (1.2 at 0):
                // local quadratic with the normal-reference bandwidth gives sd 3.8 to 4.4 at
                // 250 to 1000 rows; declared 5.0, tolerance `.95`, below the smallest truth
                // magnitude, 1.
                unit_sd: match (query, mode) {
                    (RsQuery::Curve, Mode::Frequentist) => 5.0,
                    _ => 1.8,
                },
            }
        }
    }
}

// -------------------------------------------------------------- the executions

/// One execution of `spec` on `data`: the `query` over `grid` (a single level for
/// [`RsQuery::Level`]), with a response band at `level` where the estimator takes one.
fn rs_study(
    spec: &RsSpec,
    mode: Mode,
    (via, suite): Variant,
    data: TabularData,
    (query, grid): (RsQuery, &[f64]),
    level: f64,
) -> Study {
    let (treatment, outcome) = (v(spec.treatment), v(spec.outcome));
    let functional = match query {
        RsQuery::Level => antecedent_core::ResponseFunctional::InterventionResponse {
            outcome,
            interventions: std::sync::Arc::from([antecedent_core::Intervention::set(
                treatment,
                antecedent_core::Value::f64(grid[0]),
            )]),
        },
        RsQuery::Curve => antecedent_core::ResponseFunctional::MeanCurve {
            outcome,
            treatment: antecedent_core::ContinuousDomain::new(
                treatment,
                antecedent_core::GridSpec::Values(grid.to_vec().into()),
            ),
        },
    };
    let builder = spec
        .structure
        .attach(Study::tabular(data), via)
        .query(antecedent_core::CausalQuery::Response(antecedent_core::ResponseQuery::new(
            functional,
        )))
        .inference(mode.inference())
        .refute(suite);
    let builder = match (spec.law, mode) {
        // A Response query resamples only when a replicate count is requested; the
        // general-ID band is the plug-in bootstrap SE at the default count.
        (RsLaw::FrontDoor, Mode::Frequentist) => builder.bootstrap_replicates(omitted_bootstrap()),
        (RsLaw::FrontDoor, Mode::Bayesian) => builder.bootstrap_replicates(0),
        (RsLaw::Adjustable, _) => builder.bootstrap_replicates(0).response_options(
            antecedent_estimate::ContinuousResponseOptions {
                confidence_level: level,
                ..antecedent_estimate::ContinuousResponseOptions::default()
            },
        ),
    };
    builder.build().unwrap_or_else(|e| panic!("{} {via:?} {suite:?} {grid:?}: {e}", spec.dgp))
}

/// Score the response points and bands of each returned variant.
fn rs_coverage(
    test: &'static str,
    family: u64,
    (law, class, query): (RsLaw, RsClass, RsQuery),
    mode: Mode,
    (record_base, variants): (bool, &[Variant]),
) {
    let spec = rs_spec(law, class, query, mode);
    let coordinate = Coordinate {
        test,
        dgp: spec.dgp,
        family,
        estimator: spec.estimator,
        interval: spec.interval,
        variants,
    };
    let study = |seed, execution| {
        rs_study(
            &spec,
            mode,
            execution,
            spec.sample(seed),
            (spec.query, &spec.grid),
            REPORTED_LEVEL,
        )
    };
    measure_published_response_from(
        coordinate.cell(),
        &spec.targets,
        |_| spec.targets.iter().map(|target| target.truth).collect(),
        |rep, variant| Some(coordinate.run(rep, variant, &study)),
        &(0..spec.targets.len()).collect::<Vec<_>>(),
        usize::from(!record_base),
        PointTolerance::design_se(spec.unit_sd),
    );
}

macro_rules! rs_coverage_tests {
    ($(
        $(#[$attr:meta])*
        $name:ident: $family:literal,
        $(
            $law:ident, $class:ident, $query:ident, $mode:ident,
            $record:literal [$(($via:ident, $suite:ident)),+ $(,)?]
        ),+;
    )+) => {$(
        $(#[$attr])*
        #[test]
        #[ignore = "measurement: run via assurance/measurement.sh"]
        fn $name() {
            sharing_base(|| {$(
                rs_coverage(
                    stringify!($name),
                    $family,
                    (RsLaw::$law, RsClass::$class, RsQuery::$query),
                    Mode::$mode,
                    ($record, &[$(($via, RefuteSuite::$suite)),+]),
                );
            )+});
        }
    )+};
}

rs_coverage_tests! {
    /// `E[Y | do(T = 1)] = 0.596` over a one-atom ADMG posterior: the atom's
    /// Bayesian-bootstrap credible interval.
    #[doc = "antecedent-measurement-group 849 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Bayesian/cheap all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l95.intervention_response_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.admg.bayesian.none.l95.intervention_response_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Bayesian/cheap all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l95.intervention_response_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.admg.bayesian.none.l95.intervention_response_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l95.intervention_response_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.admg.bayesian.none.l95.intervention_response_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Bayesian/full all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l95.intervention_response_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.intervention_response.admg.bayesian.none.l95.intervention_response_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Bayesian/full all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l95.intervention_response_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.intervention_response.admg.bayesian.none.l95.intervention_response_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/graph_posterior/Bayesian/full all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l95.intervention_response_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.intervention_response.admg.bayesian.none.l95.intervention_response_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    intervention_response_admg_graph_posterior_bayesian_coverage: 0xFE50_0001,
        FrontDoor, Admg, Level, Bayesian, true [
            (Posterior, Cheap), (Posterior, Full),
        ],
        // `E[Y | do(T = 1)] = 0.596` on the given front-door ADMG, Bayesian.
        FrontDoor, Admg, Level, Bayesian, true [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ];
    /// `E[Y | do(T = 1)] = 0.596` on the given front-door ADMG (general ID,
    /// `functional.effect`).
    #[doc = "antecedent-measurement-group 850 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Frequentist/cheap all_observed.mean.complete cov.intervention_response.admg.frequentist.bootstrap_se.l95.intervention_response_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.admg.frequentist.none.l95.intervention_response_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Frequentist/cheap all_observed.mean.complete cov.intervention_response.admg.frequentist.bootstrap_se.l95.intervention_response_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.admg.frequentist.none.l95.intervention_response_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.intervention_response.admg.frequentist.bootstrap_se.l95.intervention_response_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.admg.frequentist.none.l95.intervention_response_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Frequentist/full all_observed.mean.complete cov.intervention_response.admg.frequentist.bootstrap_se.l95.intervention_response_admg_given_frequentist_functional_effect_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.intervention_response.admg.frequentist.none.l95.intervention_response_admg_given_frequentist_functional_effect_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Frequentist/full all_observed.mean.complete cov.intervention_response.admg.frequentist.bootstrap_se.l95.intervention_response_admg_given_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.intervention_response.admg.frequentist.none.l95.intervention_response_admg_given_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/graph_posterior/Frequentist/full all_observed.mean.complete cov.intervention_response.admg.frequentist.bootstrap_se.l95.intervention_response_admg_given_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.intervention_response.admg.frequentist.none.l95.intervention_response_admg_given_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_graph_posterior"]
    intervention_response_admg_given_frequentist_functional_effect_coverage: 0xFE50_0002,
        FrontDoor, Admg, Level, Frequentist, true [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        // `E[Y | do(T = 1)] = 0.596` of the front-door table over a one-atom ADMG posterior:
        // the atom's plug-in bootstrap-SE interval.
        FrontDoor, Admg, Level, Frequentist, true [
            (Posterior, Cheap), (Posterior, Full),
        ];
    /// `E[Y | do(T = 1)] = 3` on the given ADMG `z -> t -> y` with no bidirected edge
    /// (adjustment, `response.intervention_gcomp`).
    #[doc = "antecedent-measurement-group 851 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Frequentist/cheap all_observed.mean.complete cov.intervention_response.admg.frequentist.analytic_se.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.admg.frequentist.none.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Frequentist/cheap all_observed.mean.complete cov.intervention_response.admg.frequentist.analytic_se.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.admg.frequentist.none.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Frequentist/full all_observed.mean.complete cov.intervention_response.admg.frequentist.analytic_se.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.intervention_response.admg.frequentist.none.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Frequentist/full all_observed.mean.complete cov.intervention_response.admg.frequentist.analytic_se.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.intervention_response.admg.frequentist.none.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete cov.intervention_response.temporal_admg.frequentist.analytic_se.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.frequentist.none.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete cov.intervention_response.temporal_admg.frequentist.analytic_se.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.frequentist.none.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete cov.intervention_response.temporal_admg.frequentist.analytic_se.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.frequentist.none.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete cov.intervention_response.temporal_admg.frequentist.analytic_se.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.frequentist.none.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete cov.intervention_response.temporal_admg.frequentist.analytic_se.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.frequentist.none.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete cov.intervention_response.temporal_admg.frequentist.analytic_se.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.frequentist.none.l95.intervention_response_admg_given_frequentist_intervention_gcomp_coverage.v2_validation_none.v2_structure_accepted"]
    intervention_response_admg_given_frequentist_intervention_gcomp_coverage: 0xFE50_0003,
        Adjustable, Admg, Level, Frequentist, true [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ],
        // `E[Y | do(T = 1)] = 3` on the given adjustment-identified `TemporalAdmg` lift
        // (`response.intervention_gcomp`).
        Adjustable, TemporalAdmg, Level, Frequentist, true [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    /// `E[Y | do(T = 1)] = 0.596` over a one-atom `TemporalAdmg` posterior, Bayesian.
    #[doc = "antecedent-measurement-group 852 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete cov.intervention_response.temporal_admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.bayesian.none.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete cov.intervention_response.temporal_admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.bayesian.none.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.intervention_response.temporal_admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.bayesian.none.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete cov.intervention_response.temporal_admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.bayesian.none.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete cov.intervention_response.temporal_admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.bayesian.none.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete cov.intervention_response.temporal_admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.bayesian.none.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete cov.intervention_response.temporal_admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.bayesian.none.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete cov.intervention_response.temporal_admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.bayesian.none.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete cov.intervention_response.temporal_admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.bayesian.none.l95.intervention_response_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
    intervention_response_temporal_admg_graph_posterior_bayesian_coverage: 0xFE50_0007,
        FrontDoor, TemporalAdmg, Level, Bayesian, true [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        // `E[Y | do(T = 1)] = 0.596` on the given `TemporalAdmg` lift, Bayesian.
        FrontDoor, TemporalAdmg, Level, Bayesian, true [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    /// The front-door curve `[0.314, 0.596]` over a one-atom `TemporalAdmg` posterior,
    /// Bayesian.
    #[doc = "antecedent-measurement-group 853 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior.t_1"]
    response_curve_temporal_admg_graph_posterior_bayesian_coverage: 0xFE50_0009,
        FrontDoor, TemporalAdmg, Curve, Bayesian, true [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        // The front-door curve `[0.314, 0.596]` on the given `TemporalAdmg` lift, Bayesian.
        FrontDoor, TemporalAdmg, Curve, Bayesian, true [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    /// The front-door curve `[0.314, 0.596]` on the given `TemporalAdmg` lift
    /// (`functional.effect`).
    #[doc = "antecedent-measurement-group 854 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_full.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_full.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_full.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_full.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_none.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_none.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_none.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_none.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_none.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_none.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_none.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_none.v2_structure_accepted.t_1"]
    response_curve_temporal_admg_given_frequentist_functional_effect_coverage: 0xFE50_000A,
        FrontDoor, TemporalAdmg, Curve, Frequentist, true [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 2484 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_none.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_none.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.bootstrap_se.l95.response_curve_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_none.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_none.v2_structure_graph_posterior.t_1"]
    response_curve_temporal_admg_graph_posterior_frequentist_functional_effect_coverage: 0xFE50_0400,
        // The front-door curve `[0.314, 0.596]` over a one-atom `TemporalAdmg` posterior.
        FrontDoor, TemporalAdmg, Curve, Frequentist, true [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    /// The curve `1 + 2a` at `a = -1, 0, 1` on the given adjustment-identified `TemporalAdmg`
    /// lift (`response.kennedy_dr`).
    #[doc = "antecedent-measurement-group 855 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.v2_structure_accepted.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.v2_structure_accepted.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.v2_structure_accepted.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.v2_structure_accepted.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.v2_structure_accepted.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_cheap.v2_structure_accepted.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.v2_structure_accepted.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_full.v2_structure_accepted.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_none.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_none.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_none.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_none.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_none.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_none.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_none.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_none.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_none.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_none.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete cov.response_curve.temporal_admg.frequentist.analytic_se.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_none.v2_structure_accepted.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.frequentist.none.l95.response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage.v2_validation_none.v2_structure_accepted.t__1"]
    response_curve_temporal_admg_given_frequentist_kennedy_dr_coverage: 0xFE50_000B,
        Adjustable, TemporalAdmg, Curve, Frequentist, true [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        // The curve `1 + 2a` at `a = -1, 0, 1` on the given adjustment-identified ADMG
        // (`response.kennedy_dr`).
        Adjustable, Admg, Curve, Frequentist, true [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ];
    /// The curve `1 + 2a` at `a = -1, 0, 1` on the given adjustment-identified `TemporalAdmg`
    /// lift (`response.bayesian`).
    #[doc = "antecedent-measurement-group 856 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete cov.response_curve.temporal_admg.bayesian.posterior_quantile.l95.response_curve_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none.v2_structure_accepted.t__1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.response_curve.temporal_admg.bayesian.none.l95.response_curve_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none.v2_structure_accepted.t__1"]
    response_curve_temporal_admg_given_bayesian_response_bayesian_coverage: 0xFE50_000D,
        Adjustable, TemporalAdmg, Curve, Bayesian, true [
            (Explicit, None), (Accepted, None),
        ];
    /// `E[Y | do(T = 1)] = 0.596` on the given `TemporalAdmg` lift (`functional.effect`).
    #[doc = "antecedent-measurement-group 857 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete cov.intervention_response.temporal_admg.frequentist.bootstrap_se.l95.intervention_response_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.frequentist.none.l95.intervention_response_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete cov.intervention_response.temporal_admg.frequentist.bootstrap_se.l95.intervention_response_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.frequentist.none.l95.intervention_response_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete cov.intervention_response.temporal_admg.frequentist.bootstrap_se.l95.intervention_response_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.frequentist.none.l95.intervention_response_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete cov.intervention_response.temporal_admg.frequentist.bootstrap_se.l95.intervention_response_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.frequentist.none.l95.intervention_response_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete cov.intervention_response.temporal_admg.frequentist.bootstrap_se.l95.intervention_response_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Frequentist/none all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.frequentist.none.l95.intervention_response_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete cov.intervention_response.temporal_admg.frequentist.bootstrap_se.l95.intervention_response_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Frequentist/none all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.frequentist.none.l95.intervention_response_temporal_admg_given_frequentist_functional_effect_coverage.v2_validation_none.v2_structure_accepted"]
    intervention_response_temporal_admg_given_frequentist_functional_effect_coverage: 0xFE50_000E,
        FrontDoor, TemporalAdmg, Level, Frequentist, true [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ];
    #[doc = "antecedent-measurement-group 2485 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.intervention_response.temporal_admg.frequentist.bootstrap_se.l95.intervention_response_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.frequentist.none.l95.intervention_response_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete cov.intervention_response.temporal_admg.frequentist.bootstrap_se.l95.intervention_response_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.frequentist.none.l95.intervention_response_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_full.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete cov.intervention_response.temporal_admg.frequentist.bootstrap_se.l95.intervention_response_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_none.v2_structure_graph_posterior"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/graph_posterior/Frequentist/none all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.frequentist.none.l95.intervention_response_temporal_admg_graph_posterior_frequentist_functional_effect_coverage.v2_validation_none.v2_structure_graph_posterior"]
    intervention_response_temporal_admg_graph_posterior_frequentist_functional_effect_coverage: 0xFE50_0401,
        // `E[Y | do(T = 1)] = 0.596` over a one-atom `TemporalAdmg` posterior on the table.
        FrontDoor, TemporalAdmg, Level, Frequentist, true [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ];
    /// `E[Y | do(T = 1)] = 3` on the given adjustment-identified `TemporalAdmg` lift
    /// (`response.bayesian`).
    #[doc = "antecedent-measurement-group 858 grid"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Bayesian/cheap all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.admg.bayesian.none.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Bayesian/cheap all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.admg.bayesian.none.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Bayesian/full all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.intervention_response.admg.bayesian.none.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Bayesian/full all_observed.mean.complete cov.intervention_response.admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/Admg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.intervention_response.admg.bayesian.none.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete cov.intervention_response.temporal_admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.bayesian.none.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_cheap"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete cov.intervention_response.temporal_admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.bayesian.none.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete cov.intervention_response.temporal_admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.bayesian.none.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_full"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete cov.intervention_response.temporal_admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.bayesian.none.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete cov.intervention_response.temporal_admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/explicit/Bayesian/none all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.bayesian.none.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete cov.intervention_response.temporal_admg.bayesian.posterior_quantile.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    #[doc = "antecedent-measurement-assay matrix:InterventionResponse/TemporalAdmg/accepted/Bayesian/none all_observed.mean.complete.point_accuracy cov.intervention_response.temporal_admg.bayesian.none.l95.intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
    intervention_response_temporal_admg_given_bayesian_response_bayesian_coverage: 0xFE50_0011,
        Adjustable, TemporalAdmg, Level, Bayesian, true [
            (Explicit, None), (Accepted, None), (Explicit, Cheap), (Accepted, Cheap),
            (Explicit, Full), (Accepted, Full),
        ],
        // `E[Y | do(T = 1)] = 3` on the given adjustment-identified ADMG (`response.bayesian`).
        Adjustable, Admg, Level, Bayesian, true [
            (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full), (Accepted, Full),
        ];
    /// The front-door curve `[0.314, 0.596]` over a one-atom ADMG posterior.
    #[doc = "antecedent-measurement-group 859 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/cheap all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/cheap all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Frequentist/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_full.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_full.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/full all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_full.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_full.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/full all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Frequentist/full all_observed.mean.complete cov.response_curve.admg.frequentist.bootstrap_se.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Frequentist/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.frequentist.none.l95.response_curve_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior.t_1"]
    response_curve_admg_graph_posterior_frequentist_coverage: 0xFE50_0012,
        FrontDoor, Admg, Curve, Frequentist, false [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        // The front-door curve `[0.314, 0.596]` on the given front-door ADMG
        // (`functional.effect`).
        FrontDoor, Admg, Curve, Frequentist, false [
            (Explicit, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ];
    /// The front-door curve `[0.314, 0.596]` over a one-atom ADMG posterior, Bayesian.
    #[doc = "antecedent-measurement-group 860 grid"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Bayesian/cheap all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.bayesian.none.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Bayesian/cheap all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.bayesian.none.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Bayesian/cheap all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.bayesian.none.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Bayesian/cheap all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.bayesian.none.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.bayesian.none.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Bayesian/cheap all_observed.mean.complete.point_accuracy cov.response_curve.admg.bayesian.none.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Bayesian/full all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_full.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.bayesian.none.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_full.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Bayesian/full all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_full.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/explicit/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.bayesian.none.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_full.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Bayesian/full all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.bayesian.none.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Bayesian/full all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/accepted/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.bayesian.none.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Bayesian/full all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.bayesian.none.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.t_0"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Bayesian/full all_observed.mean.complete cov.response_curve.admg.bayesian.posterior_quantile.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.t_1"]
    #[doc = "antecedent-measurement-assay matrix:ResponseCurve/Admg/graph_posterior/Bayesian/full all_observed.mean.complete.point_accuracy cov.response_curve.admg.bayesian.none.l95.response_curve_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior.t_1"]
    response_curve_admg_graph_posterior_bayesian_coverage: 0xFE50_0013,
        FrontDoor, Admg, Curve, Bayesian, false [
            (Posterior, None), (Posterior, Cheap), (Posterior, Full),
        ],
        // The front-door curve `[0.314, 0.596]` on the given front-door ADMG, Bayesian.
        FrontDoor, Admg, Curve, Bayesian, false [
            (Explicit, None), (Explicit, Cheap), (Accepted, Cheap), (Explicit, Full),
            (Accepted, Full),
        ];
}
// ---------------------------------------------------------------- temporal window
//
// The pulse, sustained and conditional contrasts and the natural mediation decomposition
// that read the unrolled window of a stationary template: a `TemporalAdmg` (given, accepted
// or as a one-atom graph posterior of lagged `TemporalAdmg` atoms) and a `TemporalPag`
// (given, accepted or as a one-atom graph posterior of lagged `Pag` atoms).
//
// The laws are the two binary stationary structural processes of
// `assurance/verification/conformance/estimate/temporal_window_truth` (`reference.py`), every noise uniform on
// equally likely bins. The rows of a window table are overlapping windows of one dependent
// series, so they are not iid draws of a finite population: each replicate simulates the
// structural process itself, started in its stationary law, and the population value of
// each reported functional is the fixture's exact enumerated truth.
//
// The window functional is a plug-in on the lag-aligned window table. Its Frequentist
// interval is `estimate ± z·se` from the circular-block bootstrap of consecutive windows
// (199 replicates; the estimate records the row-block family, so the runtime reports
// `circular_block_se`), re-formed at 0.90 from the same SE. Its Bayesian interval is the
// equal-tailed quantile interval of the Bayesian-bootstrap draws (one Dirichlet weight per
// block), re-summarized at 0.90 from those draws. A one-atom posterior keeps the atom's own
// uncertainty and posterior, so it reports the same two intervals.

/// `r(x, w, y(t-1))` of the contrast process, indexed `[y(t-1)][x][w]`: `y(t) = 1` when a
/// draw uniform on four bins falls below it.
const TW_CONTRAST_THRESHOLD: [[[usize; 2]; 2]; 2] = [[[0, 1], [2, 1]], [[2, 3], [4, 3]]];

/// `q(x, w)` of the mediation process, indexed `[x][w]`: `m = 1` when a draw uniform on four
/// bins falls below it.
const TW_MEDIATOR_THRESHOLD: [[usize; 2]; 2] = [[1, 2], [2, 3]];

/// `s(x, m)` of the mediation process, indexed `[x][m]`: `y = 1` when a draw uniform on two
/// bins falls below it.
const TW_OUTCOME_THRESHOLD: [[usize; 2]; 2] = [[0, 1], [1, 1]];

/// Base series length of the pulse contrasts (plain and conditional); `grid_n` measures
/// `n/2, n, 2n`.
///
/// The window template licenses the parent-only plug-in: every factor of the
/// identified functional is read on its variables' window parents, so its rarest conditioning
/// cell, `(y(t-1), x(t), w(t))`, has probability `1/8` and every cell is present at the
/// smallest grid point and in every half-sample refit (`window.stretch_50`,
/// `window.split_half`). The size is set by precision instead. The design these contrasts were
/// first measured at read every factor at full history on `n = 64000`; the size here gives
/// the parent-only plug-in the same precision: `64000` times the ratio of the two estimators'
/// long-run variances. The variances are the delta method's influence of each plug-in on the
/// 512 cell masses of the three-period window law, summed over the autocovariances of
/// overlapping windows of one series (lags beyond the window's two-period overlap are zero
/// to simulation error on a 4,000,000-period series): pulse `.928^2` at full history against
/// `.386^2` on window parents, a ratio of `.173`, so `n >= 11072`.
const TW_PULSE_BASE_N: usize = 11_200;

/// Base series length of the sustained contrasts (plain and conditional); `grid_n` measures
/// `n/2, n, 2n`.
///
/// As for [`TW_PULSE_BASE_N`]: the sustained plug-in's long-run sd is `1.432` at full history
/// and `1.183` on window parents, a variance ratio of `.683`, so `n >= 43686` for the
/// precision of the full-history design at `n = 64000`.
const TW_SUSTAINED_BASE_N: usize = 44_000;

/// Base series length of the mediation decomposition; `grid_n` measures `n/2, n, 2n`.
///
/// The edge g-formula reads `P(w)`, `P(m | x, w)` and `P(y | x, m)` at the pulse period: the
/// rarest conditioning cell `(x, m) = (0, 1)` has probability `3/16`, so every cell is present
/// at the smallest grid point and in every half-sample refit. The size is the ~1000 rows the
/// tabular `functional.effect` coverage designs use.
const TW_MEDIATION_BASE_N: usize = 1_000;

/// Fixture of the exact enumerated window truths.
fn tw_fixture() -> Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/temporal_window_truth/expected.json"
    ))
    .unwrap()
}

/// `n` periods of `x, y, w` from the contrast process: `x`, `w` fair coins,
/// `y(t) = 1[U(t) < r(x(t), w(t), y(t-1))]` with `U` uniform on four bins.
///
/// The mean of `r` over `(x, w)` is 1 after `y = 0` and 3 after `y = 1`, so `y` is a Markov
/// chain with `P(1 | 0) = 1/4`, `P(1 | 1) = 3/4` and stationary law `P(y = 1) = 1/2`. The
/// period before the series draws `y` from that law (a fair coin), so the series is stationary
/// from its first period, as the fixture's window law is.
fn tw_contrast_series(n: usize, seed: u64) -> antecedent_data::TimeSeriesData {
    let mut u01 = uniform(seed, 0xFE60_C0A7);
    let mut bin = |bins: usize| ((u01() * bins as f64) as usize).min(bins - 1);
    let mut y_prev = bin(2);
    let (mut x, mut y, mut w) =
        (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for _ in 0..n {
        let (xt, wt, uy) = (bin(2), bin(2), bin(4));
        let yt = usize::from(uy < TW_CONTRAST_THRESHOLD[y_prev][xt][wt]);
        x.push(xt as f64);
        y.push(yt as f64);
        w.push(wt as f64);
        y_prev = yt;
    }
    antecedent_data::TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("y", y.as_slice()), ("w", w.as_slice())],
        1,
    )
    .unwrap()
}

/// `n` periods of `c, x, w, m, y` from the mediation process: `c`, `w` fair coins,
/// `x(t) = 1[Ux < 1 + 2 c(t-1)]` (`Ux` on four bins), `m = 1[Um < q(x, w)]` (`Um` on four
/// bins), `y = 1[Uy < s(x, m)]` (`Uy` on two bins).
///
/// `c` is iid, so drawing the period before the series as a fair coin starts the process in
/// its stationary law.
fn tw_mediation_series(n: usize, seed: u64) -> antecedent_data::TimeSeriesData {
    let mut u01 = uniform(seed, 0xFE60_3ED1);
    let mut bin = |bins: usize| ((u01() * bins as f64) as usize).min(bins - 1);
    let mut c_prev = bin(2);
    let mut columns: [Vec<f64>; 5] = std::array::from_fn(|_| Vec::with_capacity(n));
    for _ in 0..n {
        let (ct, ux, wt, um, uy) = (bin(2), bin(4), bin(2), bin(4), bin(2));
        let xt = usize::from(ux < 1 + 2 * c_prev);
        let mt = usize::from(um < TW_MEDIATOR_THRESHOLD[xt][wt]);
        let yt = usize::from(uy < TW_OUTCOME_THRESHOLD[xt][mt]);
        for (column, value) in columns.iter_mut().zip([ct, xt, wt, mt, yt]) {
            column.push(value as f64);
        }
        c_prev = ct;
    }
    antecedent_data::TimeSeriesData::from_f64_columns(
        ["c", "x", "w", "m", "y"].into_iter().zip(columns.iter().map(Vec::as_slice)),
        1,
    )
    .unwrap()
}

/// The generating template of the contrast process (`x = 0`, `y = 1`, `w = 2`):
/// `x -> y`, `w -> y` within a period and `y(t-1) -> y(t)`.
fn tw_contrast_template() -> TemporalAdmg {
    use antecedent_core::Lag;
    let mut graph = TemporalAdmg::empty();
    let y1 = graph.add_lagged(v(1), Lag::from_raw(1)).unwrap();
    let x0 = graph.add_lagged(v(0), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = graph.add_lagged(v(2), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = graph.add_lagged(v(1), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(y1, y0).unwrap();
    graph.insert_directed(w0, y0).unwrap();
    graph.insert_directed(x0, y0).unwrap();
    graph
}

/// The generating template of the mediation process (`c = 0`, `x = 1`, `w = 2`, `m = 3`,
/// `y = 4`): `c(t-1) -> x`, `x -> m`, `w -> m`, `m -> y`, `x -> y`.
fn tw_mediation_admg() -> TemporalAdmg {
    use antecedent_core::Lag;
    let mut graph = TemporalAdmg::empty();
    let c1 = graph.add_lagged(v(0), Lag::from_raw(1)).unwrap();
    let x0 = graph.add_lagged(v(1), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = graph.add_lagged(v(2), Lag::CONTEMPORANEOUS).unwrap();
    let m0 = graph.add_lagged(v(3), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = graph.add_lagged(v(4), Lag::CONTEMPORANEOUS).unwrap();
    for (from, to) in [(c1, x0), (x0, m0), (w0, m0), (m0, y0), (x0, y0)] {
        graph.insert_directed(from, to).unwrap();
    }
    graph
}

/// The mediation template as a `TemporalPag`: every edge into `m` and `y` and out of `x` is
/// visible (`c(t-1)` points into `x`, `w` into `m`), so the class holds one functional.
fn tw_mediation_pag() -> TemporalPag {
    use antecedent_core::Lag;
    let mut graph = TemporalPag::empty();
    let c1 = graph.add_lagged(v(0), Lag::from_raw(1)).unwrap();
    let x0 = graph.add_lagged(v(1), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = graph.add_lagged(v(2), Lag::CONTEMPORANEOUS).unwrap();
    let m0 = graph.add_lagged(v(3), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = graph.add_lagged(v(4), Lag::CONTEMPORANEOUS).unwrap();
    for (from, to) in [(c1, x0), (x0, m0), (w0, m0), (m0, y0), (x0, y0)] {
        graph.insert_directed(from, to).unwrap();
    }
    graph
}

/// A graph posterior holding all its mass on one stationary lagged template: the
/// contemporaneous edges and the lag-1 directed edges `(lag, from, to)`, as a lagged
/// `TemporalAdmg` atom (no lagged latent confounder) or a lagged `Pag` atom.
fn tw_lagged_posterior(
    nodes: usize,
    kind: GraphPosteriorAtomKind,
    contemporaneous: &[(u32, u32)],
    lagged: &[(u32, usize, usize)],
) -> GraphPosterior {
    let lag_mask =
        lagged.iter().fold(antecedent_discovery::LagMask::EMPTY, |word, &(lag, from, to)| {
            antecedent_discovery::with_lagged_edge(word, nodes, lag, from, to, true).unwrap()
        });
    let posterior = GraphPosterior::from_atoms(
        nodes,
        vec![1.0],
        vec![directed_mask(nodes, contemporaneous)],
        vec![0.0; nodes * nodes],
        vec![0.0; nodes * nodes],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("single_atom_temporal_window"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(kind)
    .with_lagged_marginals(1, vec![0.0; nodes * nodes])
    .unwrap()
    .with_lag_masks(vec![lag_mask])
    .unwrap();
    match kind {
        GraphPosteriorAtomKind::TemporalAdmg => {
            posterior.with_lag_bidirected_masks(vec![antecedent_discovery::LagMask::EMPTY]).unwrap()
        }
        _ => posterior,
    }
}

/// The analyses of this family, each with its law, graph, query and truth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TwDesign {
    /// `do(x(1))` read at `y(2)`: truth `1/8`. The treatment moves `P(y(1) = 1)` from
    /// `(1/8 + 5/8)/2 = 3/8` to `(3/8 + 7/8)/2 = 5/8`, and `y(2)` follows `y(1)` with
    /// `P(1 | 1) - P(1 | 0) = 3/4 - 1/4`, so the contrast is `1/4 · 1/2 = 1/8`.
    Pulse,
    /// `do(x(1), x(2))` read at `y(2)`: truth `3/8`. Under the active policy
    /// `E[y(2)] = 3/8 · 3/8 + 5/8 · 7/8 = 44/64`; under the control policy
    /// `5/8 · 1/8 + 3/8 · 5/8 = 20/64`; the contrast is `24/64 = 3/8`.
    Sustained,
    /// The pulse conditioned on `w(1)`, which no treated period reaches: `w` is independent of
    /// the treatment and of the outcome's history, so the averaged conditional contrast is
    /// the pulse's `1/8`.
    ConditionalPulse,
    /// The sustained contrast conditioned on `w(1)`: `3/8`, as for the conditional pulse.
    ConditionalSustained,
    /// The pure natural indirect effect `E[Y(0, M(1))] - E[Y(0, M(0))]` of `x` on `y` through
    /// `m` at the pulse period, on the `TemporalAdmg`: truth `1/8`. Under `x = 0` the outcome
    /// is `1` with probability `m/2`, and `P(M(1) = 1) = (2 + 3)/8 = 5/8`,
    /// `P(M(0) = 1) = (1 + 2)/8 = 3/8`, so the effect is `(5/8 - 3/8)/2 = 1/8`.
    MediationAdmg,
    /// The same natural indirect effect on the `TemporalPag` of the same template: `1/8`.
    MediationPag,
}

impl TwDesign {
    /// The fixture's exact enumerated truth, checked against its closed form.
    fn truth(self) -> f64 {
        let fixture = tw_fixture();
        let (value, exact) = match self {
            Self::Pulse => (&fixture["contrast"]["truth"]["pulse"], 0.125),
            Self::Sustained => (&fixture["contrast"]["truth"]["sustained"], 0.375),
            Self::ConditionalPulse => (&fixture["contrast"]["truth"]["conditional_pulse"], 0.125),
            Self::ConditionalSustained => {
                (&fixture["contrast"]["truth"]["conditional_sustained"], 0.375)
            }
            Self::MediationAdmg | Self::MediationPag => {
                (&fixture["mediation"]["truth"]["natural_indirect_effect"], 0.125)
            }
        };
        let value = value.as_f64().unwrap();
        assert!((value - exact).abs() < 1e-15, "{self:?}: fixture truth {value}");
        value
    }

    /// The `sqrt(n)`-scale sd of the window plug-in, from the delta method on the 512 cell
    /// masses of the three-period window law with every factor read on its window parents, as
    /// the estimator does, summed over the autocovariances of overlapping windows:
    /// pulse .386, sustained 1.18, the conditional contrasts the same (`w` is independent of
    /// the treatment and the outcome's history, so their influence is the unconditional one);
    /// mediation (the edge g-formula on the 16 cells of one period) .55. Each contrast is
    /// declared so its tolerance at the smallest grid point is the one the full-history design
    /// had at its 32000 rows (`3 * 2.4 / 179 = .040` for the pulse, `3 * 2.8 / 179 = .047`
    /// for the sustained contrast): pulse 1.0 (5600 rows: `3 * 1.0 / 74.8 = .040`, truth
    /// .125, 2.6 times the long-run sd), sustained 2.3 (22000 rows: `3 * 2.3 / 148 = .047`,
    /// truth .375, 1.9 times the long-run sd); the mediation periods are independent given the
    /// iid `c`, declared .75 (500 rows: tolerance `3 * .75 / 22.4 = .100`, truth .125).
    fn unit_sd(self) -> f64 {
        match self {
            Self::Pulse | Self::ConditionalPulse => 1.0,
            Self::Sustained | Self::ConditionalSustained => 2.3,
            Self::MediationAdmg | Self::MediationPag => 0.75,
        }
    }

    /// Base series length: `grid_n` measures `n/2, n, 2n`.
    fn base_n(self) -> usize {
        match self {
            Self::Pulse | Self::ConditionalPulse => TW_PULSE_BASE_N,
            Self::Sustained | Self::ConditionalSustained => TW_SUSTAINED_BASE_N,
            Self::MediationAdmg | Self::MediationPag => TW_MEDIATION_BASE_N,
        }
    }

    fn is_contrast(self) -> bool {
        matches!(
            self,
            Self::Pulse | Self::Sustained | Self::ConditionalPulse | Self::ConditionalSustained
        )
    }

    fn dgp(self) -> &'static str {
        if self.is_contrast() {
            "temporal_window_contrast_process"
        } else {
            "temporal_window_mediation_process"
        }
    }

    /// The replicate's series, which depends on `seed` only.
    fn series(self, seed: u64) -> antecedent_data::TimeSeriesData {
        if self.is_contrast() {
            tw_contrast_series(grid_rows(self.base_n()), seed)
        } else {
            tw_mediation_series(grid_rows(self.base_n()), seed)
        }
    }

    /// The window query: the pulse at the first treated period read at the next period, the
    /// sustained policy on that period and the one after it, each conditioned on `w` at the
    /// first treated period; the natural indirect effect of `x` on `y` through `m`.
    fn query(self) -> antecedent_core::CausalQuery {
        use antecedent_core::{
            CausalQuery, MediationContrast, MediationQuery, TemporalEffectQuery, TemporalPolicy,
        };
        let pulse = TemporalEffectQuery::pulse(v(0), v(1), 1.0).with_horizon_steps(2);
        let sustained = || pulse.clone().with_policy(TemporalPolicy::sustained(0, 1));
        let contrast = match self {
            Self::Pulse => pulse.clone(),
            Self::Sustained => sustained(),
            Self::ConditionalPulse => pulse.clone().with_effect_modifiers([v(2)]),
            Self::ConditionalSustained => sustained().with_effect_modifiers([v(2)]),
            Self::MediationAdmg | Self::MediationPag => {
                return CausalQuery::Mediation(MediationQuery::binary(
                    v(1),
                    v(4),
                    [v(3)],
                    MediationContrast::NaturalIndirect,
                ));
            }
        };
        CausalQuery::TemporalEffect(contrast)
    }

    /// The one-atom graph posterior of the design's template.
    fn posterior(self) -> GraphPosterior {
        let mediation = [(1, 3), (2, 3), (3, 4), (1, 4)];
        match self {
            Self::MediationAdmg => tw_lagged_posterior(
                5,
                GraphPosteriorAtomKind::TemporalAdmg,
                &mediation,
                &[(1, 0, 1)],
            ),
            Self::MediationPag => {
                tw_lagged_posterior(5, GraphPosteriorAtomKind::Pag, &mediation, &[(1, 0, 1)])
            }
            _ => tw_lagged_posterior(
                3,
                GraphPosteriorAtomKind::TemporalAdmg,
                &[(0, 1), (2, 1)],
                &[(1, 1, 1)],
            ),
        }
    }

    fn attach(self, builder: StudyBuilder, via: Via) -> StudyBuilder {
        match (self, via) {
            (_, Posterior) => builder.graph_posterior(self.posterior()),
            (Self::MediationPag, Explicit) => builder.graph(tw_mediation_pag()),
            (Self::MediationPag, Accepted) => {
                builder.graph(AcceptedGraph::from(tw_mediation_pag()))
            }
            (Self::MediationAdmg, Explicit) => builder.graph(tw_mediation_admg()),
            (Self::MediationAdmg, Accepted) => {
                builder.graph(AcceptedGraph::from(tw_mediation_admg()))
            }
            (_, Explicit) => builder.graph(tw_contrast_template()),
            (_, Accepted) => builder.graph(AcceptedGraph::from(tw_contrast_template())),
        }
    }

    fn study(self, mode: Mode, seed: u64, (via, suite): Variant) -> Study {
        self.attach(Study::series(self.series(seed)), via)
            .query(self.query())
            .inference(mode.inference())
            .refute(suite)
            .build()
            .unwrap()
    }
}

/// A given template, explicit and accepted, under every validation mode.
const TW_GIVEN: &[Variant] = &[
    (Explicit, RefuteSuite::None),
    (Explicit, RefuteSuite::Cheap),
    (Explicit, RefuteSuite::Full),
    (Accepted, RefuteSuite::None),
    (Accepted, RefuteSuite::Cheap),
    (Accepted, RefuteSuite::Full),
];

/// A one-atom graph posterior under every validation mode.
const TW_POSTERIOR: &[Variant] = &[
    (Posterior, RefuteSuite::None),
    (Posterior, RefuteSuite::Cheap),
    (Posterior, RefuteSuite::Full),
];

/// `IntervalMethod::as_str()` the window functional reports: the circular-block bootstrap SE
/// (the estimate records the row-block family) or the posterior quantiles.
fn tw_interval(mode: Mode) -> &'static str {
    match mode {
        Mode::Frequentist => "circular_block_se",
        Mode::Bayesian => mode.interval(),
    }
}

/// Measure one coordinate of the family: the design's scalar against its exact truth.
fn tw_measure(test: &'static str, family: u64, mode: Mode, design: TwDesign, variants: &[Variant]) {
    let truth = design.truth();
    measure_coordinate(
        &Coordinate {
            test,
            dgp: design.dgp(),
            family,
            estimator: FUNCTIONAL,
            interval: tw_interval(mode),
            variants,
        },
        Target::new(truth),
        design.unit_sd(),
        move |seed, variant| design.study(mode, seed, variant),
    );
}

#[doc = "antecedent-measurement-group 837 grid"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/explicit/Frequentist/cheap sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.frequentist.circular_block_se.l95.sustained_effect_temporal_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/explicit/Frequentist/cheap sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.frequentist.none.l95.sustained_effect_temporal_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/accepted/Frequentist/cheap sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.frequentist.circular_block_se.l95.sustained_effect_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/accepted/Frequentist/cheap sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.frequentist.none.l95.sustained_effect_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/explicit/Frequentist/full sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.frequentist.circular_block_se.l95.sustained_effect_temporal_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/explicit/Frequentist/full sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.frequentist.none.l95.sustained_effect_temporal_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/accepted/Frequentist/full sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.frequentist.circular_block_se.l95.sustained_effect_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/accepted/Frequentist/full sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.frequentist.none.l95.sustained_effect_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/explicit/Frequentist/none sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.frequentist.circular_block_se.l95.sustained_effect_temporal_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/explicit/Frequentist/none sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.frequentist.none.l95.sustained_effect_temporal_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/accepted/Frequentist/none sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.frequentist.circular_block_se.l95.sustained_effect_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/accepted/Frequentist/none sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.frequentist.none.l95.sustained_effect_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn sustained_effect_temporal_admg_given_frequentist_coverage() {
    sharing_base(|| {
        tw_measure(
            "sustained_effect_temporal_admg_given_frequentist_coverage",
            0xFE60_0002,
            Mode::Frequentist,
            TwDesign::Sustained,
            TW_GIVEN,
        );
    });
}

#[doc = "antecedent-measurement-group 2486 grid"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/graph_posterior/Frequentist/cheap sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.frequentist.circular_block_se.l95.sustained_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/graph_posterior/Frequentist/cheap sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.frequentist.none.l95.sustained_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/graph_posterior/Frequentist/full sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.frequentist.circular_block_se.l95.sustained_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/graph_posterior/Frequentist/full sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.frequentist.none.l95.sustained_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/graph_posterior/Frequentist/none sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.frequentist.circular_block_se.l95.sustained_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/graph_posterior/Frequentist/none sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.frequentist.none.l95.sustained_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn sustained_effect_temporal_admg_graph_posterior_frequentist_coverage() {
    sharing_base(|| {
        tw_measure(
            "sustained_effect_temporal_admg_graph_posterior_frequentist_coverage",
            0xFE60_0400,
            Mode::Frequentist,
            TwDesign::Sustained,
            TW_POSTERIOR,
        );
    });
}

#[doc = "antecedent-measurement-group 838 grid"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/explicit/Bayesian/cheap sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.bayesian.posterior_quantile.l95.sustained_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/explicit/Bayesian/cheap sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.bayesian.none.l95.sustained_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/accepted/Bayesian/cheap sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.bayesian.posterior_quantile.l95.sustained_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/accepted/Bayesian/cheap sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.bayesian.none.l95.sustained_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/explicit/Bayesian/full sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.bayesian.posterior_quantile.l95.sustained_effect_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/explicit/Bayesian/full sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.bayesian.none.l95.sustained_effect_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/accepted/Bayesian/full sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.bayesian.posterior_quantile.l95.sustained_effect_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/accepted/Bayesian/full sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.bayesian.none.l95.sustained_effect_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/explicit/Bayesian/none sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.bayesian.posterior_quantile.l95.sustained_effect_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/explicit/Bayesian/none sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.bayesian.none.l95.sustained_effect_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/accepted/Bayesian/none sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.bayesian.posterior_quantile.l95.sustained_effect_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/accepted/Bayesian/none sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.bayesian.none.l95.sustained_effect_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn sustained_effect_temporal_admg_given_bayesian_coverage() {
    sharing_base(|| {
        tw_measure(
            "sustained_effect_temporal_admg_given_bayesian_coverage",
            0xFE60_0003,
            Mode::Bayesian,
            TwDesign::Sustained,
            TW_GIVEN,
        );
    });
}

#[doc = "antecedent-measurement-group 2487 grid"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/graph_posterior/Bayesian/cheap sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.bayesian.posterior_quantile.l95.sustained_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/graph_posterior/Bayesian/cheap sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.bayesian.none.l95.sustained_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/graph_posterior/Bayesian/full sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.bayesian.posterior_quantile.l95.sustained_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/graph_posterior/Bayesian/full sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.bayesian.none.l95.sustained_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/graph_posterior/Bayesian/none sustained:2.h2.all_observed cov.sustained_effect.temporal_admg.bayesian.posterior_quantile.l95.sustained_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:SustainedEffect/TemporalAdmg/graph_posterior/Bayesian/none sustained:2.h2.all_observed.point_accuracy cov.sustained_effect.temporal_admg.bayesian.none.l95.sustained_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn sustained_effect_temporal_admg_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        tw_measure(
            "sustained_effect_temporal_admg_graph_posterior_bayesian_coverage",
            0xFE60_0401,
            Mode::Bayesian,
            TwDesign::Sustained,
            TW_POSTERIOR,
        );
    });
}

#[doc = "antecedent-measurement-group 839 grid"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/explicit/Bayesian/cheap pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_pulse_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/explicit/Bayesian/cheap pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.bayesian.none.l95.temporal_conditional_pulse_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/accepted/Bayesian/cheap pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_pulse_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/accepted/Bayesian/cheap pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.bayesian.none.l95.temporal_conditional_pulse_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/explicit/Bayesian/full pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_pulse_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/explicit/Bayesian/full pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.bayesian.none.l95.temporal_conditional_pulse_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/accepted/Bayesian/full pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_pulse_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/accepted/Bayesian/full pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.bayesian.none.l95.temporal_conditional_pulse_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/explicit/Bayesian/none pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_pulse_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/explicit/Bayesian/none pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.bayesian.none.l95.temporal_conditional_pulse_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/accepted/Bayesian/none pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_pulse_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/accepted/Bayesian/none pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.bayesian.none.l95.temporal_conditional_pulse_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_conditional_pulse_temporal_admg_given_bayesian_coverage() {
    sharing_base(|| {
        tw_measure(
            "temporal_conditional_pulse_temporal_admg_given_bayesian_coverage",
            0xFE60_0005,
            Mode::Bayesian,
            TwDesign::ConditionalPulse,
            TW_GIVEN,
        );
    });
}

#[doc = "antecedent-measurement-group 2488 grid"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/graph_posterior/Bayesian/cheap pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/graph_posterior/Bayesian/cheap pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.bayesian.none.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/graph_posterior/Bayesian/full pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/graph_posterior/Bayesian/full pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.bayesian.none.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/graph_posterior/Bayesian/none pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/graph_posterior/Bayesian/none pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.bayesian.none.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_conditional_pulse_temporal_admg_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        tw_measure(
            "temporal_conditional_pulse_temporal_admg_graph_posterior_bayesian_coverage",
            0xFE60_0402,
            Mode::Bayesian,
            TwDesign::ConditionalPulse,
            TW_POSTERIOR,
        );
    });
}

#[doc = "antecedent-measurement-group 840 grid"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/explicit/Bayesian/cheap sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_sustained_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/explicit/Bayesian/cheap sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.bayesian.none.l95.temporal_conditional_sustained_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/accepted/Bayesian/cheap sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_sustained_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/accepted/Bayesian/cheap sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.bayesian.none.l95.temporal_conditional_sustained_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/explicit/Bayesian/full sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_sustained_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/explicit/Bayesian/full sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.bayesian.none.l95.temporal_conditional_sustained_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/accepted/Bayesian/full sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_sustained_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/accepted/Bayesian/full sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.bayesian.none.l95.temporal_conditional_sustained_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/explicit/Bayesian/none sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_sustained_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/explicit/Bayesian/none sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.bayesian.none.l95.temporal_conditional_sustained_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/accepted/Bayesian/none sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_sustained_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/accepted/Bayesian/none sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.bayesian.none.l95.temporal_conditional_sustained_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_conditional_sustained_temporal_admg_given_bayesian_coverage() {
    sharing_base(|| {
        tw_measure(
            "temporal_conditional_sustained_temporal_admg_given_bayesian_coverage",
            0xFE60_0007,
            Mode::Bayesian,
            TwDesign::ConditionalSustained,
            TW_GIVEN,
        );
    });
}

#[doc = "antecedent-measurement-group 2489 grid"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/graph_posterior/Bayesian/cheap sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/graph_posterior/Bayesian/cheap sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.bayesian.none.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/graph_posterior/Bayesian/full sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/graph_posterior/Bayesian/full sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.bayesian.none.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/graph_posterior/Bayesian/none sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.bayesian.posterior_quantile.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/graph_posterior/Bayesian/none sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.bayesian.none.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_conditional_sustained_temporal_admg_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        tw_measure(
            "temporal_conditional_sustained_temporal_admg_graph_posterior_bayesian_coverage",
            0xFE60_0403,
            Mode::Bayesian,
            TwDesign::ConditionalSustained,
            TW_POSTERIOR,
        );
    });
}

#[doc = "antecedent-measurement-group 841 grid"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/explicit/Frequentist/cheap pulse.h2.all_observed cov.pulse_effect.temporal_admg.frequentist.circular_block_se.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/explicit/Frequentist/cheap pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.frequentist.none.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/accepted/Frequentist/cheap pulse.h2.all_observed cov.pulse_effect.temporal_admg.frequentist.circular_block_se.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/accepted/Frequentist/cheap pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.frequentist.none.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/graph_posterior/Frequentist/cheap pulse.h2.all_observed cov.pulse_effect.temporal_admg.frequentist.circular_block_se.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/graph_posterior/Frequentist/cheap pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.frequentist.none.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/explicit/Frequentist/full pulse.h2.all_observed cov.pulse_effect.temporal_admg.frequentist.circular_block_se.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/explicit/Frequentist/full pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.frequentist.none.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/accepted/Frequentist/full pulse.h2.all_observed cov.pulse_effect.temporal_admg.frequentist.circular_block_se.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/accepted/Frequentist/full pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.frequentist.none.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/graph_posterior/Frequentist/full pulse.h2.all_observed cov.pulse_effect.temporal_admg.frequentist.circular_block_se.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/graph_posterior/Frequentist/full pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.frequentist.none.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/explicit/Frequentist/none pulse.h2.all_observed cov.pulse_effect.temporal_admg.frequentist.circular_block_se.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/explicit/Frequentist/none pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.frequentist.none.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/accepted/Frequentist/none pulse.h2.all_observed cov.pulse_effect.temporal_admg.frequentist.circular_block_se.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/accepted/Frequentist/none pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.frequentist.none.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/graph_posterior/Frequentist/none pulse.h2.all_observed cov.pulse_effect.temporal_admg.frequentist.circular_block_se.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/graph_posterior/Frequentist/none pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.frequentist.none.l95.pulse_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn pulse_effect_temporal_admg_graph_posterior_frequentist_coverage() {
    sharing_base(|| {
        {
            tw_measure(
                "pulse_effect_temporal_admg_graph_posterior_frequentist_coverage",
                0xFE60_0008,
                Mode::Frequentist,
                TwDesign::Pulse,
                TW_POSTERIOR,
            );
        }
        {
            tw_measure(
                "pulse_effect_temporal_admg_graph_posterior_frequentist_coverage",
                0xFE60_0008,
                Mode::Frequentist,
                TwDesign::Pulse,
                TW_GIVEN,
            );
        }
    });
}

#[doc = "antecedent-measurement-group 842 grid"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/explicit/Bayesian/cheap pulse.h2.all_observed cov.pulse_effect.temporal_admg.bayesian.posterior_quantile.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/explicit/Bayesian/cheap pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.bayesian.none.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/accepted/Bayesian/cheap pulse.h2.all_observed cov.pulse_effect.temporal_admg.bayesian.posterior_quantile.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/accepted/Bayesian/cheap pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.bayesian.none.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/graph_posterior/Bayesian/cheap pulse.h2.all_observed cov.pulse_effect.temporal_admg.bayesian.posterior_quantile.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/graph_posterior/Bayesian/cheap pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.bayesian.none.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/explicit/Bayesian/full pulse.h2.all_observed cov.pulse_effect.temporal_admg.bayesian.posterior_quantile.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/explicit/Bayesian/full pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.bayesian.none.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/accepted/Bayesian/full pulse.h2.all_observed cov.pulse_effect.temporal_admg.bayesian.posterior_quantile.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/accepted/Bayesian/full pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.bayesian.none.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/graph_posterior/Bayesian/full pulse.h2.all_observed cov.pulse_effect.temporal_admg.bayesian.posterior_quantile.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/graph_posterior/Bayesian/full pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.bayesian.none.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/explicit/Bayesian/none pulse.h2.all_observed cov.pulse_effect.temporal_admg.bayesian.posterior_quantile.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/explicit/Bayesian/none pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.bayesian.none.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/accepted/Bayesian/none pulse.h2.all_observed cov.pulse_effect.temporal_admg.bayesian.posterior_quantile.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/accepted/Bayesian/none pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.bayesian.none.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/graph_posterior/Bayesian/none pulse.h2.all_observed cov.pulse_effect.temporal_admg.bayesian.posterior_quantile.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:PulseEffect/TemporalAdmg/graph_posterior/Bayesian/none pulse.h2.all_observed.point_accuracy cov.pulse_effect.temporal_admg.bayesian.none.l95.pulse_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn pulse_effect_temporal_admg_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        {
            tw_measure(
                "pulse_effect_temporal_admg_graph_posterior_bayesian_coverage",
                0xFE60_0009,
                Mode::Bayesian,
                TwDesign::Pulse,
                TW_POSTERIOR,
            );
        }
        {
            tw_measure(
                "pulse_effect_temporal_admg_graph_posterior_bayesian_coverage",
                0xFE60_0009,
                Mode::Bayesian,
                TwDesign::Pulse,
                TW_GIVEN,
            );
        }
    });
}

#[doc = "antecedent-measurement-group 843 grid"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/explicit/Frequentist/cheap pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/explicit/Frequentist/cheap pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.frequentist.none.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/accepted/Frequentist/cheap pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/accepted/Frequentist/cheap pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.frequentist.none.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/graph_posterior/Frequentist/cheap pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/graph_posterior/Frequentist/cheap pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.frequentist.none.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/explicit/Frequentist/full pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/explicit/Frequentist/full pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.frequentist.none.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/accepted/Frequentist/full pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/accepted/Frequentist/full pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.frequentist.none.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/graph_posterior/Frequentist/full pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/graph_posterior/Frequentist/full pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.frequentist.none.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/explicit/Frequentist/none pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/explicit/Frequentist/none pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.frequentist.none.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/accepted/Frequentist/none pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/accepted/Frequentist/none pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.frequentist.none.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/graph_posterior/Frequentist/none pulse.h2.all_observed cov.temporal_conditional_pulse.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalPulse/TemporalAdmg/graph_posterior/Frequentist/none pulse.h2.all_observed.point_accuracy cov.temporal_conditional_pulse.temporal_admg.frequentist.none.l95.temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage() {
    sharing_base(|| {
        {
            tw_measure(
                "temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage",
                0xFE60_000C,
                Mode::Frequentist,
                TwDesign::ConditionalPulse,
                TW_POSTERIOR,
            );
        }
        {
            tw_measure(
                "temporal_conditional_pulse_temporal_admg_graph_posterior_frequentist_coverage",
                0xFE60_000C,
                Mode::Frequentist,
                TwDesign::ConditionalPulse,
                TW_GIVEN,
            );
        }
    });
}

#[doc = "antecedent-measurement-group 844 grid"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/explicit/Frequentist/cheap sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/explicit/Frequentist/cheap sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.frequentist.none.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/accepted/Frequentist/cheap sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/accepted/Frequentist/cheap sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.frequentist.none.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/graph_posterior/Frequentist/cheap sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/graph_posterior/Frequentist/cheap sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.frequentist.none.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/explicit/Frequentist/full sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/explicit/Frequentist/full sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.frequentist.none.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/accepted/Frequentist/full sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/accepted/Frequentist/full sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.frequentist.none.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/graph_posterior/Frequentist/full sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/graph_posterior/Frequentist/full sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.frequentist.none.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/explicit/Frequentist/none sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/explicit/Frequentist/none sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.frequentist.none.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/accepted/Frequentist/none sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/accepted/Frequentist/none sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.frequentist.none.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/graph_posterior/Frequentist/none sustained:2.h2.all_observed cov.temporal_conditional_sustained.temporal_admg.frequentist.circular_block_se.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalConditionalSustained/TemporalAdmg/graph_posterior/Frequentist/none sustained:2.h2.all_observed.point_accuracy cov.temporal_conditional_sustained.temporal_admg.frequentist.none.l95.temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage() {
    sharing_base(|| {
        {
            tw_measure(
                "temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage",
                0xFE60_000E,
                Mode::Frequentist,
                TwDesign::ConditionalSustained,
                TW_POSTERIOR,
            );
        }
        {
            tw_measure(
                "temporal_conditional_sustained_temporal_admg_graph_posterior_frequentist_coverage",
                0xFE60_000E,
                Mode::Frequentist,
                TwDesign::ConditionalSustained,
                TW_GIVEN,
            );
        }
    });
}

#[doc = "antecedent-measurement-group 845 grid"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/explicit/Frequentist/cheap natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.frequentist.circular_block_se.l95.temporal_mediation_effect_temporal_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/explicit/Frequentist/cheap natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.frequentist.none.l95.temporal_mediation_effect_temporal_admg_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/accepted/Frequentist/cheap natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.frequentist.circular_block_se.l95.temporal_mediation_effect_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/accepted/Frequentist/cheap natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.frequentist.none.l95.temporal_mediation_effect_temporal_admg_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/explicit/Frequentist/full natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.frequentist.circular_block_se.l95.temporal_mediation_effect_temporal_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/explicit/Frequentist/full natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.frequentist.none.l95.temporal_mediation_effect_temporal_admg_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/accepted/Frequentist/full natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.frequentist.circular_block_se.l95.temporal_mediation_effect_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/accepted/Frequentist/full natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.frequentist.none.l95.temporal_mediation_effect_temporal_admg_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/explicit/Frequentist/none natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.frequentist.circular_block_se.l95.temporal_mediation_effect_temporal_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/explicit/Frequentist/none natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.frequentist.none.l95.temporal_mediation_effect_temporal_admg_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/accepted/Frequentist/none natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.frequentist.circular_block_se.l95.temporal_mediation_effect_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/accepted/Frequentist/none natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.frequentist.none.l95.temporal_mediation_effect_temporal_admg_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_mediation_effect_temporal_admg_given_frequentist_coverage() {
    sharing_base(|| {
        tw_measure(
            "temporal_mediation_effect_temporal_admg_given_frequentist_coverage",
            0xFE60_0010,
            Mode::Frequentist,
            TwDesign::MediationAdmg,
            TW_GIVEN,
        );
    });
}

#[doc = "antecedent-measurement-group 2490 grid"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/graph_posterior/Frequentist/cheap natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.frequentist.circular_block_se.l95.temporal_mediation_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/graph_posterior/Frequentist/cheap natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.frequentist.none.l95.temporal_mediation_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/graph_posterior/Frequentist/full natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.frequentist.circular_block_se.l95.temporal_mediation_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/graph_posterior/Frequentist/full natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.frequentist.none.l95.temporal_mediation_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/graph_posterior/Frequentist/none natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.frequentist.circular_block_se.l95.temporal_mediation_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/graph_posterior/Frequentist/none natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.frequentist.none.l95.temporal_mediation_effect_temporal_admg_graph_posterior_frequentist_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_mediation_effect_temporal_admg_graph_posterior_frequentist_coverage() {
    sharing_base(|| {
        tw_measure(
            "temporal_mediation_effect_temporal_admg_graph_posterior_frequentist_coverage",
            0xFE60_0404,
            Mode::Frequentist,
            TwDesign::MediationAdmg,
            TW_POSTERIOR,
        );
    });
}

#[doc = "antecedent-measurement-group 846 grid"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/explicit/Bayesian/cheap natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/explicit/Bayesian/cheap natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.bayesian.none.l95.temporal_mediation_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/accepted/Bayesian/cheap natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/accepted/Bayesian/cheap natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.bayesian.none.l95.temporal_mediation_effect_temporal_admg_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/explicit/Bayesian/full natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/explicit/Bayesian/full natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.bayesian.none.l95.temporal_mediation_effect_temporal_admg_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/accepted/Bayesian/full natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/accepted/Bayesian/full natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.bayesian.none.l95.temporal_mediation_effect_temporal_admg_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/explicit/Bayesian/none natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/explicit/Bayesian/none natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.bayesian.none.l95.temporal_mediation_effect_temporal_admg_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/accepted/Bayesian/none natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/accepted/Bayesian/none natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.bayesian.none.l95.temporal_mediation_effect_temporal_admg_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_mediation_effect_temporal_admg_given_bayesian_coverage() {
    sharing_base(|| {
        tw_measure(
            "temporal_mediation_effect_temporal_admg_given_bayesian_coverage",
            0xFE60_0011,
            Mode::Bayesian,
            TwDesign::MediationAdmg,
            TW_GIVEN,
        );
    });
}

#[doc = "antecedent-measurement-group 2491 grid"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/graph_posterior/Bayesian/cheap natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/graph_posterior/Bayesian/cheap natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.bayesian.none.l95.temporal_mediation_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/graph_posterior/Bayesian/full natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/graph_posterior/Bayesian/full natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.bayesian.none.l95.temporal_mediation_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/graph_posterior/Bayesian/none natural_indirect.all_observed cov.temporal_mediation_effect.temporal_admg.bayesian.posterior_quantile.l95.temporal_mediation_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalAdmg/graph_posterior/Bayesian/none natural_indirect.all_observed.point_accuracy cov.temporal_mediation_effect.temporal_admg.bayesian.none.l95.temporal_mediation_effect_temporal_admg_graph_posterior_bayesian_coverage.v2_validation_none.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_mediation_effect_temporal_admg_graph_posterior_bayesian_coverage() {
    sharing_base(|| {
        tw_measure(
            "temporal_mediation_effect_temporal_admg_graph_posterior_bayesian_coverage",
            0xFE60_0405,
            Mode::Bayesian,
            TwDesign::MediationAdmg,
            TW_POSTERIOR,
        );
    });
}

/// The natural indirect effect on the window of the mediation template's `TemporalPag`.
///
/// The unrolled window's MAG completions are read through every ADMG sharing their
/// m-separation model, and those identify the components by different functionals, so the
/// execution takes the class route (`estimate_pag_class_components`) and publishes the class
/// identified set: Imbens-Manski over circular-block shared replicates at 0.95 (Frequentist),
/// the product-posterior envelope at 0.90 (Bayesian). The generating template is one of the
/// candidates and the confounding the others add touches only `c(t-1) -> x` and `w -> m`, so
/// every candidate takes the natural indirect effect 1/8 on the stationary law.
fn tw_identified_set(test: &'static str, family: u64, mode: Mode) {
    let design = TwDesign::MediationPag;
    measure_identified_set(
        &SetCoordinate {
            test,
            dgp: design.dgp(),
            family,
            mode,
            variants: TW_GIVEN,
            target: "the population identified set, the point at the natural indirect effect \
                     every candidate functional takes on the stationary window law",
        },
        design.truth(),
        move |seed, variant| design.study(mode, seed, variant),
    );
}

#[doc = "antecedent-measurement-group 847 grid"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalPag/explicit/Frequentist/cheap natural_indirect.all_observed cov.temporal_mediation_effect.temporal_pag.frequentist.identified_set.l95.temporal_mediation_effect_temporal_pag_given_frequentist_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalPag/accepted/Frequentist/cheap natural_indirect.all_observed cov.temporal_mediation_effect.temporal_pag.frequentist.identified_set.l95.temporal_mediation_effect_temporal_pag_given_frequentist_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalPag/explicit/Frequentist/full natural_indirect.all_observed cov.temporal_mediation_effect.temporal_pag.frequentist.identified_set.l95.temporal_mediation_effect_temporal_pag_given_frequentist_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalPag/accepted/Frequentist/full natural_indirect.all_observed cov.temporal_mediation_effect.temporal_pag.frequentist.identified_set.l95.temporal_mediation_effect_temporal_pag_given_frequentist_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalPag/explicit/Frequentist/none natural_indirect.all_observed cov.temporal_mediation_effect.temporal_pag.frequentist.identified_set.l95.temporal_mediation_effect_temporal_pag_given_frequentist_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalPag/accepted/Frequentist/none natural_indirect.all_observed cov.temporal_mediation_effect.temporal_pag.frequentist.identified_set.l95.temporal_mediation_effect_temporal_pag_given_frequentist_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_mediation_effect_temporal_pag_given_frequentist_coverage() {
    tw_identified_set(
        "temporal_mediation_effect_temporal_pag_given_frequentist_coverage",
        0xFE60_0014,
        Mode::Frequentist,
    );
}

#[doc = "antecedent-measurement-group 848 grid"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalPag/explicit/Bayesian/cheap natural_indirect.all_observed cov.temporal_mediation_effect.temporal_pag.bayesian.identified_set.l90.temporal_mediation_effect_temporal_pag_given_bayesian_coverage.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalPag/accepted/Bayesian/cheap natural_indirect.all_observed cov.temporal_mediation_effect.temporal_pag.bayesian.identified_set.l90.temporal_mediation_effect_temporal_pag_given_bayesian_coverage.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalPag/explicit/Bayesian/full natural_indirect.all_observed cov.temporal_mediation_effect.temporal_pag.bayesian.identified_set.l90.temporal_mediation_effect_temporal_pag_given_bayesian_coverage.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalPag/accepted/Bayesian/full natural_indirect.all_observed cov.temporal_mediation_effect.temporal_pag.bayesian.identified_set.l90.temporal_mediation_effect_temporal_pag_given_bayesian_coverage.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalPag/explicit/Bayesian/none natural_indirect.all_observed cov.temporal_mediation_effect.temporal_pag.bayesian.identified_set.l90.temporal_mediation_effect_temporal_pag_given_bayesian_coverage.v2_validation_none"]
#[doc = "antecedent-measurement-assay matrix:TemporalMediationEffect/TemporalPag/accepted/Bayesian/none natural_indirect.all_observed cov.temporal_mediation_effect.temporal_pag.bayesian.identified_set.l90.temporal_mediation_effect_temporal_pag_given_bayesian_coverage.v2_validation_none.v2_structure_accepted"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn temporal_mediation_effect_temporal_pag_given_bayesian_coverage() {
    tw_identified_set(
        "temporal_mediation_effect_temporal_pag_given_bayesian_coverage",
        0xFE60_0015,
        Mode::Bayesian,
    );
}

#[doc = "antecedent-measurement-group 2687 grid"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/explicit/Frequentist/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.frequentist.none.l95.counterfactual_pag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/explicit/Frequentist/full counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.frequentist.none.l95.counterfactual_pag_graph_posterior_frequentist_validation_measurement.v2_validation_full"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/accepted/Frequentist/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.frequentist.none.l95.counterfactual_pag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/accepted/Frequentist/full counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.frequentist.none.l95.counterfactual_pag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_accepted"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/graph_posterior/Frequentist/cheap counterfactual.mean_ite cov.counterfactual.pag.frequentist.bootstrap_se.l95.counterfactual_pag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/graph_posterior/Frequentist/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.frequentist.none.l95.counterfactual_pag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/graph_posterior/Frequentist/full counterfactual.mean_ite cov.counterfactual.pag.frequentist.bootstrap_se.l95.counterfactual_pag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/graph_posterior/Frequentist/full counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.frequentist.none.l95.counterfactual_pag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_pag_graph_posterior_frequentist_validation_measurement() {
    sharing_base(|| {
        let pin = cw_posterior_pin();
        cw_measure(
            "counterfactual_pag_graph_posterior_frequentist_validation_measurement",
            "cross_world_side_path_pag_atom",
            0xFE30_0300,
            Mode::Frequentist,
            &[(Posterior, RefuteSuite::Cheap), (Posterior, RefuteSuite::Full)],
            &cw_side_path_counterfactual(&pin, Structure::Pag(cw_side_path_pag())),
        );
        let pin = cw_class_pin();
        cw_point(
            "counterfactual_pag_graph_posterior_frequentist_validation_measurement",
            "cross_world_side_path_pag",
            0xFE30_0300,
            &[
                (Explicit, RefuteSuite::Cheap),
                (Accepted, RefuteSuite::Cheap),
                (Explicit, RefuteSuite::Full),
                (Accepted, RefuteSuite::Full),
            ],
            &cw_side_path_counterfactual(&pin, Structure::Pag(cw_side_path_pag())),
        );
    });
}

#[doc = "antecedent-measurement-group 2688 grid"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/explicit/Bayesian/cheap counterfactual.mean_ite cov.counterfactual.pag.bayesian.posterior_quantile.l95.counterfactual_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/explicit/Bayesian/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.bayesian.none.l95.counterfactual_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/explicit/Bayesian/full counterfactual.mean_ite cov.counterfactual.pag.bayesian.posterior_quantile.l95.counterfactual_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/explicit/Bayesian/full counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.bayesian.none.l95.counterfactual_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/accepted/Bayesian/cheap counterfactual.mean_ite cov.counterfactual.pag.bayesian.posterior_quantile.l95.counterfactual_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/accepted/Bayesian/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.bayesian.none.l95.counterfactual_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/accepted/Bayesian/full counterfactual.mean_ite cov.counterfactual.pag.bayesian.posterior_quantile.l95.counterfactual_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/accepted/Bayesian/full counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.bayesian.none.l95.counterfactual_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_accepted.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/graph_posterior/Bayesian/cheap counterfactual.mean_ite cov.counterfactual.pag.bayesian.posterior_quantile.l95.counterfactual_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/graph_posterior/Bayesian/cheap counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.bayesian.none.l95.counterfactual_pag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/graph_posterior/Bayesian/full counterfactual.mean_ite cov.counterfactual.pag.bayesian.posterior_quantile.l95.counterfactual_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
#[doc = "antecedent-measurement-assay matrix:Counterfactual/Pag/graph_posterior/Bayesian/full counterfactual.mean_ite.point_accuracy cov.counterfactual.pag.bayesian.none.l95.counterfactual_pag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior.published"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn counterfactual_pag_graph_posterior_bayesian_validation_measurement() {
    sharing_base(|| {
        let pin = cw_posterior_pin();
        cw_measure(
            "counterfactual_pag_graph_posterior_bayesian_validation_measurement",
            "cross_world_side_path_pag_atom",
            0xFE30_0301,
            Mode::Bayesian,
            &[(Posterior, RefuteSuite::Cheap), (Posterior, RefuteSuite::Full)],
            &cw_side_path_counterfactual(&pin, Structure::Pag(cw_side_path_pag())),
        );
        let pin = cw_class_pin();
        cw_measure(
            "counterfactual_pag_graph_posterior_bayesian_validation_measurement",
            "cross_world_side_path_pag",
            0xFE30_0301,
            Mode::Bayesian,
            &[
                (Explicit, RefuteSuite::Cheap),
                (Accepted, RefuteSuite::Cheap),
                (Explicit, RefuteSuite::Full),
                (Accepted, RefuteSuite::Full),
            ],
            &cw_side_path_counterfactual(&pin, Structure::Pag(cw_side_path_pag())),
        );
    });
}

#[doc = "antecedent-measurement-group 2689 grid"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/graph_posterior/Frequentist/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.frequentist.none.l95.nested_counterfactual_effect_dag_graph_posterior_frequentist_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/graph_posterior/Frequentist/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.frequentist.none.l95.nested_counterfactual_effect_dag_graph_posterior_frequentist_validation_measurement.v2_validation_full.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn nested_counterfactual_effect_dag_graph_posterior_frequentist_validation_measurement() {
    let pin = cw_class_pin();
    cw_point(
        "nested_counterfactual_effect_dag_graph_posterior_frequentist_validation_measurement",
        "cross_world_front_door_mediator_dag_atom",
        0xFE30_0302,
        &[(Posterior, RefuteSuite::Cheap), (Posterior, RefuteSuite::Full)],
        &cw_front_door_direct(
            &pin,
            Structure::Dag { nodes: 3, edges: vec![(0, 1), (0, 2), (1, 2)] },
        ),
    );
}

#[doc = "antecedent-measurement-group 2690 grid"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/graph_posterior/Bayesian/cheap natural_direct_shared_exogenous cov.nested_counterfactual_effect.dag.bayesian.posterior_quantile.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/graph_posterior/Bayesian/cheap natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.bayesian.none.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_validation_measurement.v2_validation_cheap.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/graph_posterior/Bayesian/full natural_direct_shared_exogenous cov.nested_counterfactual_effect.dag.bayesian.posterior_quantile.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior"]
#[doc = "antecedent-measurement-assay matrix:NestedCounterfactualEffect/Dag/graph_posterior/Bayesian/full natural_direct_shared_exogenous.point_accuracy cov.nested_counterfactual_effect.dag.bayesian.none.l95.nested_counterfactual_effect_dag_graph_posterior_bayesian_validation_measurement.v2_validation_full.v2_structure_graph_posterior"]
#[test]
#[ignore = "measurement: run via assurance/measurement.sh"]
fn nested_counterfactual_effect_dag_graph_posterior_bayesian_validation_measurement() {
    let pin = cw_class_pin();
    cw_measure(
        "nested_counterfactual_effect_dag_graph_posterior_bayesian_validation_measurement",
        "cross_world_front_door_mediator_dag_atom",
        0xFE30_0303,
        Mode::Bayesian,
        &[(Posterior, RefuteSuite::Cheap), (Posterior, RefuteSuite::Full)],
        &cw_front_door_direct(
            &pin,
            Structure::Dag { nodes: 3, edges: vec![(0, 1), (0, 2), (1, 2)] },
        ),
    );
}
