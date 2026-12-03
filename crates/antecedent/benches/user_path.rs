//! User-path jobs the speed program measures, through the one compiled path every analysis
//! takes: `Study` build, `Study::compile`, `Study::prepare`, `PreparedStudy::estimate*` and
//! `CompiledExecution::run`.
//!
//! Groups:
//!
//! * `user_path_*`: end-to-end `Study::run` jobs on one shared fixture.
//! * `recipe_*`: the data-free decision `support::recipe` makes for a coordinate, for every one
//!   of the axis coordinates and for one representative coordinate per route family.
//! * `route_family/<family>/{compile,study_run,compiled_execution}`: compile and execute one
//!   representative study per route family (static adjustment, temporal, mediation, GCM
//!   attribution, graph posterior, graphless, construction).
//! * `replicates/<loop>/<small|medium>`: the replicate loops, with the replicate or draw count
//!   as the throughput element: bootstrap and posterior draws for the static, temporal and
//!   graph-posterior routes, and the mechanism-refit loops (`attribute_replicates`) of the
//!   change attribution under Bayesian row weights and under bootstrap counts.
//! * `compiler_overhead/*`: the same propensity-weighting bootstrap fit through the raw
//!   estimator and through each stage of the compiled path.
//!
//! A `hot_paths.md` row, not a merge blocker; `gate_release.sh` smokes it with the other bench
//! targets. `--test` uses toy sizes. Build with `--features development`: a release build
//! refuses a route that has no current verification record, so without it the routes whose
//! records are owed are not timed. Full 10⁴ / 10⁵ numbers are local:
//! `USER_PATH_N=10000 cargo bench -p antecedent --features development --bench user_path`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(missing_docs, reason = "bench binaries are not public API")]

use std::sync::Arc;
use std::time::Instant;

use antecedent::discovery::{GraphPosterior, SamplingSummary};
use antecedent::support::{
    SupportCell, SupportGraphClass, SupportInference, SupportQuery, SupportStructure,
    SupportValidation, axis_product, classify, construction_units, recipe, supported_cells,
};
use antecedent::{
    AssociationQuery, BayesianConfig, CompiledExecution, InferenceMode, RefuteSuite, Study,
};
use antecedent_core::{
    AssociationFunctional, AssociationOutcome, AssumptionSet, AttributeQuery, AttributeTarget,
    AverageEffectQuery, CausalQuery, ChangeAttributionQuery, ChangeEstimator, ChangeMeasure,
    ContinuousDomain, ExecutionContext, GridSpec, Intervention, Lag, MediationContrast,
    MediationQuery, PopulationSelector, ResponseFunctional, ResponseQuery, TemporalEffectQuery,
    TemporalPolicy, Value, VariableId,
};
use antecedent_data::{TabularData, TimeSeriesData};
use antecedent_discovery::set_edge;
use antecedent_estimate::{PropensityEstimationWorkspace, PropensityWeighting};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_graph::{Dag, DenseNodeId, TemporalDag, ensure_lagged};
use antecedent_prob::InferenceDiagnostics;
use criterion::{Bencher, Criterion, Throughput, black_box, criterion_group, criterion_main};

fn job_n() -> usize {
    std::env::var("USER_PATH_N").ok().and_then(|s| s.parse().ok()).unwrap_or(64)
}

fn bootstrap() -> u32 {
    if job_n() >= 10_000 { 199 } else { 8 }
}

fn draws() -> usize {
    if job_n() >= 10_000 { 400 } else { 16 }
}

fn ctx() -> ExecutionContext {
    let threads = std::env::var("USER_PATH_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(antecedent_core::default_user_threads);
    ExecutionContext::production(11, threads)
}

fn columns(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut z = vec![0.0; n];
    let mut t = vec![0.0; n];
    let mut y = vec![0.0; n];
    for i in 0..n {
        let u = (i as f64 + 0.5) * 0.017;
        z[i] = u.sin();
        t[i] = if (i % 2) == 0 { 1.0 } else { 0.0 };
        y[i] = 2.0 * t[i] + z[i] + 0.1 * (i as f64 * 0.13).cos();
    }
    (z, t, y)
}

fn tabular(n: usize) -> TabularData {
    let (z, t, y) = columns(n);
    TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())])
        .unwrap()
}

fn dag() -> Dag {
    let mut graph = Dag::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(0)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph
}

fn ate_query() -> CausalQuery {
    CausalQuery::AverageEffect(AverageEffectQuery::binary_ate(
        VariableId::from_raw(0),
        VariableId::from_raw(1),
    ))
}

fn report(name: &str, ctx: &ExecutionContext, result: &antecedent::StudyResult) {
    let identify_hits =
        result.diagnostics.iter().filter(|d| d.code.as_ref() == "exec.identify.cached").count();
    eprintln!(
        "user_path {name}: n={} threads={} wall_ns={:?} copies={} bytes_borrowed={:?} identify_cache_hits={identify_hits} ate={}",
        job_n(),
        ctx.parallelism.max_threads.get(),
        result.performance.wall_time_ns,
        result.performance.copy_count,
        result.performance.bytes_borrowed,
        result.estimate().as_effect().unwrap().ate
    );
    eprintln!(
        "user_path {name} stages_ns={:?} bootstrap_requested={:?} bootstrap_ok={:?} draws={:?} early_stopped={} cancelled={}",
        result.performance.stage_timings_ns,
        result.performance.bootstrap_replicates_requested,
        result.performance.bootstrap_replicates_ok,
        result.performance.n_draws,
        result.performance.early_stopped,
        result.performance.cancelled
    );
}

#[allow(
    clippy::too_many_lines,
    reason = "registers every measured user-path group against one shared fixture"
)]
fn bench_user_path(c: &mut Criterion) {
    let n = job_n();
    let data = tabular(n);
    let graph = dag();
    let ctx = ctx();
    let threads = ctx.parallelism.max_threads.get();
    if ctx.parallelism.max_threads.get() == 1 {
        eprintln!(
            "user_path threads=1 (record this; production default is capped available_parallelism)"
        );
    }
    let ate = ate_query();

    let frequentist = Study::tabular(data.clone())
        .graph(graph.clone())
        .query(ate.clone())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(bootstrap())
        .build()
        .unwrap();
    c.bench_function(&format!("user_path_dag_ate_frequentist/n_{n}/threads_{threads}"), |b| {
        b.iter(|| {
            black_box(frequentist.clone().run(&ctx).unwrap().estimate().as_effect().unwrap().ate)
        });
    });
    let started = Instant::now();
    let freq_result = frequentist.run(&ctx).unwrap();
    report("dag_ate_frequentist", &ctx, &freq_result);
    eprintln!("user_path dag_ate_frequentist elapsed={:?}", started.elapsed());

    let prepared = frequentist.prepare(&ctx).unwrap();
    let inspect_start = Instant::now();
    black_box(prepared.inspect().unwrap());
    let inspect_elapsed = inspect_start.elapsed();
    let estimate_start = Instant::now();
    black_box(prepared.estimate(&data, &ctx).unwrap());
    let estimate_elapsed = estimate_start.elapsed();
    assert!(
        inspect_elapsed < estimate_elapsed || n < 128,
        "inspect must stay cheaper than a fit on the user path"
    );

    let bayesian = Study::tabular(data.clone())
        .graph(graph.clone())
        .query(ate.clone())
        .inference(InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(draws())))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    c.bench_function(&format!("user_path_dag_ate_bayesian_laplace/n_{n}/threads_{threads}"), |b| {
        b.iter(|| {
            black_box(bayesian.clone().run(&ctx).unwrap().estimate().as_effect().unwrap().ate)
        });
    });
    report("dag_ate_bayesian_laplace", &ctx, &bayesian.run(&ctx).unwrap());

    let level =
        CausalQuery::Response(ResponseQuery::new(ResponseFunctional::InterventionResponse {
            outcome: VariableId::from_raw(1),
            interventions: std::sync::Arc::from([Intervention::set(
                VariableId::from_raw(0),
                Value::f64(1.0),
            )]),
        }));
    let intervention = Study::tabular(data.clone())
        .graph(graph.clone())
        .query(level)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(bootstrap())
        .build()
        .unwrap();
    c.bench_function(&format!("user_path_intervention_level/n_{n}/threads_{threads}"), |b| {
        b.iter(|| {
            black_box(intervention.clone().run(&ctx).unwrap().estimate().as_effect().unwrap().ate)
        });
    });
    report("intervention_level", &ctx, &intervention.run(&ctx).unwrap());

    let kn = n.max(128);
    let ka: Vec<f64> = (0..kn).map(|i| (i as f64 * 0.71).sin()).collect();
    let ky: Vec<f64> =
        ka.iter().enumerate().map(|(i, a)| 2.0 * a + 0.1 * (i as f64 * 0.13).cos()).collect();
    let kennedy_data =
        TabularData::from_f64_columns([("t", ka.as_slice()), ("y", ky.as_slice())]).unwrap();
    let mut kennedy_dag = Dag::with_variables(2);
    kennedy_dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let kennedy = CausalQuery::Response(ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(vec![-0.5, 0.0, 0.5].into()),
        ),
    }));
    let curve = Study::tabular(kennedy_data)
        .graph(kennedy_dag)
        .query(kennedy)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .response_options(antecedent_estimate::ContinuousResponseOptions {
            bandwidth: Some(0.35),
            ..Default::default()
        })
        .build()
        .unwrap();
    c.bench_function(&format!("user_path_kennedy_curve/n_{kn}/threads_{threads}"), |b| {
        b.iter(|| black_box(curve.clone().run(&ctx).unwrap().estimate().as_effect().unwrap().ate));
    });
    report("kennedy_curve", &ctx, &curve.run(&ctx).unwrap());

    let mixture = graph_posterior_study(n, InferenceMode::Frequentist, bootstrap());
    c.bench_function(&format!("user_path_graph_posterior_mixture/n_{n}/threads_{threads}"), |b| {
        b.iter(|| {
            black_box(mixture.clone().run(&ctx).unwrap().estimate().as_effect().unwrap().ate)
        });
    });
    report("graph_posterior_mixture", &ctx, &mixture.run(&ctx).unwrap());

    let temporal = temporal_study(n, bootstrap());
    c.bench_function(&format!("user_path_temporal_pulse/n_{n}/threads_{threads}"), |b| {
        b.iter(|| {
            black_box(temporal.clone().run(&ctx).unwrap().estimate().as_effect().unwrap().ate)
        });
    });
    report("temporal_pulse", &ctx, &temporal.run(&ctx).unwrap());
}

// ---------------------------------------------------------------------------------------------
// Fixtures shared by the compiled-path groups
// ---------------------------------------------------------------------------------------------

/// Deterministic standard-normal stream (xorshift64* with Box-Muller) for the attribution table.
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

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

/// Rows of a representative route-family study: the job size, never below what every family
/// admits (the association and attribution routes need a couple of hundred rows).
fn family_rows() -> usize {
    job_n().max(200)
}

fn static_adjustment_study(n: usize) -> Study {
    Study::tabular(tabular(n))
        .graph(dag())
        .query(ate_query())
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

fn ate_study(n: usize, inference: InferenceMode, replicates: u32) -> Study {
    Study::tabular(tabular(n))
        .graph(dag())
        .query(ate_query())
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(replicates)
        .build()
        .unwrap()
}

fn temporal_study(n: usize, replicates: u32) -> Study {
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 1..n {
        x[t] = 0.2 * ((t as f64) * 0.07).sin();
        y[t] = 0.8 * x[t - 1];
    }
    let series =
        TimeSeriesData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())], 1).unwrap();
    let pulse = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
        .with_policy(TemporalPolicy::pulse(-1))
        .with_horizon_steps(1);
    let mut temporal_dag = TemporalDag::empty();
    let x1 = ensure_lagged(&mut temporal_dag, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 =
        ensure_lagged(&mut temporal_dag, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    temporal_dag.insert_directed(x1, y0).unwrap();
    Study::series(series)
        .graph(temporal_dag)
        .temporal_query(pulse)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(replicates)
        .build()
        .unwrap()
}

/// `T -> M -> Y` and `T -> Y`: a natural indirect effect through one mediator.
fn mediation_study(n: usize) -> Study {
    let t: Vec<f64> = (0..n).map(|i| if (i * 5 + 2) % 7 < 3 { 1.0 } else { 0.0 }).collect();
    let m: Vec<f64> =
        (0..n).map(|i| 0.3 + 0.9 * t[i] + 0.5 * (((i * 7 + 1) % 13) as f64 - 6.0) / 6.0).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.7 * t[i] + 1.4 * m[i] + 0.4 * (((i * 11 + 3) % 17) as f64 - 8.0) / 8.0)
        .collect();
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("m", m.as_slice()),
        ("y", y.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(0, 1), (0, 2), (1, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let mut query = MediationQuery::binary(v(0), v(2), [v(1)], MediationContrast::NaturalIndirect);
    query.control = Intervention::set(v(0), Value::f64(0.0));
    query.active = Intervention::set(v(0), Value::f64(1.0));
    Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::Mediation(query))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

/// Two periods of `x -> y` with noise; the intercept of `y` shifts by 5 in the second period.
fn two_period_table(n: usize) -> TabularData {
    let mut stream = Stream(0x2F1E_77A1);
    let x: Vec<f64> = (0..n).map(|_| stream.normal()).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, x)| {
            let shift = if i < n / 2 { 1.0 } else { 6.0 };
            shift + 2.0 * x + 0.5 * stream.normal()
        })
        .collect();
    TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap()
}

/// The change in the mean of `y` between the two periods, attributed to the mechanisms of the
/// fitted model: the fitted-model answer with no replicates, the mechanism-refit posterior
/// under Bayesian inference (`attribute_replicates` under Dirichlet weights) and the
/// mechanism-refit bootstrap under Frequentist inference with replicates (the same loop under
/// bootstrap counts, a construction of the coordinate).
fn attribution_study(n: usize, inference: InferenceMode, replicates: u32) -> Study {
    let half: usize = n / 2;
    let change = ChangeAttributionQuery::new(
        v(1),
        PopulationSelector::TimeRange { start: 0, end: half.try_into().unwrap() },
        PopulationSelector::TimeRange {
            start: half.try_into().unwrap(),
            end: n.try_into().unwrap(),
        },
    );
    let estimator = ChangeEstimator::Sampled {
        measure: ChangeMeasure::MeanDifference,
        n_samples: 400,
        seed: 3,
    };
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    Study::tabular(two_period_table(n))
        .graph(graph)
        .query(CausalQuery::Attribute(AttributeQuery::new(AttributeTarget::DistributionChange {
            change,
            estimator,
        })))
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(replicates)
        .build()
        .unwrap()
}

fn mixture_posterior() -> GraphPosterior {
    let mask_a = set_edge(0, 3, 0, 1, true);
    let mask_b = set_edge(set_edge(set_edge(0, 3, 2, 0, true), 3, 2, 1, true), 3, 0, 1, true);
    GraphPosterior::new(
        3,
        vec![0.6, 0.4],
        vec![mask_a, mask_b],
        vec![0.0; 9],
        vec![0.0; 9],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("user_path_gp"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
}

fn graph_posterior_study(n: usize, inference: InferenceMode, replicates: u32) -> Study {
    Study::tabular(tabular(n))
        .graph_posterior(mixture_posterior())
        .query(ate_query())
        .inference(inference)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(replicates)
        .build()
        .unwrap()
}

/// A descriptive association: no graph, so the study runs a graphless route.
fn graphless_study(n: usize) -> Study {
    let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
    let y: Vec<f64> =
        x.iter().enumerate().map(|(i, x)| 1.0 + 2.0 * x + 0.1 * (i as f64 * 0.13).cos()).collect();
    let data = TabularData::from_f64_columns([("y", y.as_slice()), ("x", x.as_slice())]).unwrap();
    let query = AssociationQuery::new(v(0), [v(1)])
        .with_functional(AssociationFunctional::Coefficients)
        .with_outcome_scale(AssociationOutcome::Continuous);
    Study::tabular(data)
        .query(CausalQuery::Association(query))
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
}

fn cell(
    query: SupportQuery,
    graph_class: SupportGraphClass,
    structure: SupportStructure,
    inference: SupportInference,
) -> SupportCell {
    SupportCell { query, graph_class, structure, inference, validation: SupportValidation::None }
}

/// One representative coordinate per matrix route family. The graphless family is not a matrix
/// coordinate (it has no graph); its route is selected by `Study::compile`.
fn representative_cells() -> Vec<(&'static str, SupportCell)> {
    use SupportGraphClass::{Dag as D, TemporalDag as TD};
    use SupportInference::{Bayesian, Frequentist};
    use SupportStructure::{Explicit, GraphPosterior as Posterior};
    vec![
        ("static_adjustment", cell(SupportQuery::AverageEffect, D, Explicit, Frequentist)),
        ("temporal", cell(SupportQuery::PulseEffect, TD, Explicit, Frequentist)),
        ("mediation", cell(SupportQuery::MediationEffect, D, Explicit, Frequentist)),
        ("gcm_attribution", cell(SupportQuery::ChangeAttribution, D, Explicit, Frequentist)),
        ("graph_posterior", cell(SupportQuery::AverageEffect, D, Posterior, Bayesian)),
        ("construction", cell(SupportQuery::ChangeAttribution, D, Explicit, Frequentist)),
    ]
}

// ---------------------------------------------------------------------------------------------
// Measurement helpers
// ---------------------------------------------------------------------------------------------

const STACK_BYTES: usize = 32 * 1024 * 1024;

/// Run `body` on a thread with a large stack: the attribution and posterior routes recurse
/// deeper than the default bench thread stack admits in an unoptimized build.
fn on_large_stack<R: Send>(body: impl FnOnce() -> R + Send) -> R {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(STACK_BYTES)
            .spawn_scoped(scope, body)
            .unwrap()
            .join()
            .unwrap()
    })
}

/// Time `op` against a state `build` makes, all on one large-stack thread per Criterion sample.
/// The state is built and the operation warmed once outside the timed loop, so fixture
/// construction is not charged to the route.
fn measure<T>(b: &mut Bencher<'_>, build: impl Fn() -> T + Sync, op: impl Fn(&T) + Sync) {
    b.iter_custom(|iters| {
        on_large_stack(|| {
            let state = build();
            op(&state);
            let started = Instant::now();
            for _ in 0..iters {
                op(&state);
            }
            started.elapsed()
        })
    });
}

// ---------------------------------------------------------------------------------------------
// Recipe resolution and route selection
// ---------------------------------------------------------------------------------------------

fn bench_recipe_resolution(c: &mut Criterion) {
    let cells: Vec<SupportCell> = axis_product().collect();
    let expected = SupportQuery::ALL.len()
        * SupportGraphClass::ALL.len()
        * SupportStructure::MATRIX.len()
        * SupportInference::ALL.len()
        * SupportValidation::ALL.len();
    assert_eq!(cells.len(), expected, "the axis product is the product of its axes");
    let with_recipe = cells.iter().filter(|cell| recipe(**cell).is_ok()).count();
    eprintln!(
        "recipe coordinates={} with_recipe={with_recipe} supported_cells={} construction_units={}",
        cells.len(),
        supported_cells().count(),
        construction_units().len()
    );

    c.bench_function("recipe_axis_product_enumerate", |b| {
        b.iter(|| black_box(axis_product().count()));
    });
    c.bench_function(&format!("recipe_resolve_all_coordinates/n_{}", cells.len()), |b| {
        b.iter(|| {
            let mut estimators = 0usize;
            for cell in &cells {
                if let Ok(found) = recipe(black_box(*cell)) {
                    black_box(found.route());
                    estimators += found.estimators().len();
                }
            }
            black_box(estimators)
        });
    });
    c.bench_function(&format!("recipe_classify_all_coordinates/n_{}", cells.len()), |b| {
        b.iter(|| {
            let mut supported = 0usize;
            for cell in &cells {
                supported += usize::from(matches!(
                    classify(black_box(*cell)),
                    antecedent::CellStatus::Supported
                ));
            }
            black_box(supported)
        });
    });
    c.bench_function("recipe_supported_cells_enumerate", |b| {
        b.iter(|| black_box(supported_cells().count()));
    });
    c.bench_function("recipe_construction_units_enumerate", |b| {
        b.iter(|| black_box(construction_units().len()));
    });
    for (family, coordinate) in representative_cells() {
        c.bench_function(&format!("recipe_coordinate/{family}"), |b| {
            b.iter(|| {
                black_box(
                    recipe(black_box(coordinate))
                        .ok()
                        .map(|found| (found.route(), found.estimators().len())),
                )
            });
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Compile plus execute per route family
// ---------------------------------------------------------------------------------------------

type Fixture = (Study, ExecutionContext);

struct Family {
    name: &'static str,
    build: fn(usize) -> Study,
}

fn families() -> Vec<Family> {
    vec![
        Family { name: "static_adjustment", build: static_adjustment_study },
        Family { name: "temporal", build: |n| temporal_study(n, 0) },
        Family { name: "mediation", build: mediation_study },
        Family {
            name: "gcm_attribution",
            build: |n| attribution_study(n, InferenceMode::Frequentist, 0),
        },
        Family {
            name: "graph_posterior",
            build: |n| graph_posterior_study(n, InferenceMode::Frequentist, 0),
        },
        Family { name: "graphless", build: graphless_study },
        Family {
            name: "construction",
            build: |n| attribution_study(n, InferenceMode::Frequentist, bootstrap()),
        },
    ]
}

fn bench_route_families(c: &mut Criterion) {
    let n = family_rows();
    let report_ctx = ctx();
    on_large_stack(|| {
        for family in families() {
            let study = (family.build)(n);
            let route = study
                .compile(&report_ctx)
                .map(|plan| plan.lowered().map(|lowered| format!("{:?}", lowered.route())));
            eprintln!("route_family {}: n={n} route={route:?}", family.name);
        }
    });
    let mut group = c.benchmark_group("route_family");
    group.sample_size(10);
    for family in families() {
        let build = family.build;
        let fixture = move || -> Fixture { (build(n), ctx()) };
        group.bench_function(format!("{}/compile", family.name), |b| {
            measure(b, fixture, |(study, ctx)| {
                black_box(study.compile(ctx).unwrap().lowered().is_some());
            });
        });
        group.bench_function(format!("{}/study_run", family.name), |b| {
            measure(b, fixture, |(study, ctx)| {
                black_box(study.run(ctx).unwrap().performance.wall_time_ns);
            });
        });
        group.bench_function(format!("{}/compiled_execution", family.name), |b| {
            measure(b, fixture, |(study, ctx)| {
                black_box(
                    CompiledExecution::run(study, ctx).unwrap().result().performance.cancelled,
                );
            });
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------------------------
// Replicate loops
// ---------------------------------------------------------------------------------------------

struct Scale {
    label: &'static str,
    rows: usize,
    replicates: u32,
    draws: usize,
}

/// A small and a medium problem: the job size with its replicate and draw counts, and a problem
/// sixteen times as many rows with four times the replicates and eight times the draws.
fn scales() -> [Scale; 2] {
    [
        Scale { label: "small", rows: family_rows(), replicates: bootstrap(), draws: draws() },
        Scale {
            label: "medium",
            rows: (job_n() * 16).max(2048),
            replicates: bootstrap() * 4,
            draws: draws() * 8,
        },
    ]
}

fn bench_replicate_loops(c: &mut Criterion) {
    let mut group = c.benchmark_group("replicates");
    group.sample_size(10);
    for scale in scales() {
        let Scale { label, rows, replicates, draws } = scale;
        let replicate_count = u64::from(replicates);
        let draw_count = draws as u64;

        // Bootstrap replicate loops: one refit per replicate of each route's estimator.
        group.throughput(Throughput::Elements(replicate_count));
        group.bench_function(format!("ate_bootstrap/{label}"), |b| {
            measure(
                b,
                || (ate_study(rows, InferenceMode::Frequentist, replicates), ctx()),
                |(study, ctx): &Fixture| {
                    black_box(
                        CompiledExecution::run(study, ctx).unwrap().result().performance.cancelled,
                    );
                },
            );
        });
        group.bench_function(format!("temporal_bootstrap/{label}"), |b| {
            measure(
                b,
                || (temporal_study(rows, replicates), ctx()),
                |(study, ctx): &Fixture| {
                    black_box(
                        CompiledExecution::run(study, ctx).unwrap().result().performance.cancelled,
                    );
                },
            );
        });
        group.bench_function(format!("graph_posterior_bootstrap/{label}"), |b| {
            measure(
                b,
                || (graph_posterior_study(rows, InferenceMode::Frequentist, replicates), ctx()),
                |(study, ctx): &Fixture| {
                    black_box(
                        CompiledExecution::run(study, ctx).unwrap().result().performance.cancelled,
                    );
                },
            );
        });
        // The mechanism-refit loop under bootstrap counts (`attribute_replicates`, counts).
        group.bench_function(format!("attribution_bootstrap/{label}"), |b| {
            measure(
                b,
                || (attribution_study(rows, InferenceMode::Frequentist, replicates), ctx()),
                |(study, ctx): &Fixture| {
                    black_box(
                        CompiledExecution::run(study, ctx).unwrap().result().performance.cancelled,
                    );
                },
            );
        });

        // Posterior draw loops.
        group.throughput(Throughput::Elements(draw_count));
        group.bench_function(format!("ate_laplace_draws/{label}"), |b| {
            measure(
                b,
                || {
                    let mode = InferenceMode::Bayesian(BayesianConfig::laplace().n_draws(draws));
                    (ate_study(rows, mode, 0), ctx())
                },
                |(study, ctx): &Fixture| {
                    black_box(
                        CompiledExecution::run(study, ctx).unwrap().result().performance.cancelled,
                    );
                },
            );
        });
        group.bench_function(format!("graph_posterior_conjugate_draws/{label}"), |b| {
            measure(
                b,
                || {
                    let mode = InferenceMode::Bayesian(
                        BayesianConfig::conjugate().n_draws(draws).prior_scale(30.0),
                    );
                    (graph_posterior_study(rows, mode, 0), ctx())
                },
                |(study, ctx): &Fixture| {
                    black_box(
                        CompiledExecution::run(study, ctx).unwrap().result().performance.cancelled,
                    );
                },
            );
        });
        // The mechanism-refit loop under Dirichlet row weights (`attribute_replicates`, weights).
        group.bench_function(format!("attribution_bayesian_draws/{label}"), |b| {
            measure(
                b,
                || {
                    let mode = InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws));
                    (attribution_study(rows, mode, 0), ctx())
                },
                |(study, ctx): &Fixture| {
                    black_box(
                        CompiledExecution::run(study, ctx).unwrap().result().performance.cancelled,
                    );
                },
            );
        });
    }
    group.finish();
}

// ---------------------------------------------------------------------------------------------
// What the compiler adds to a raw estimator call
// ---------------------------------------------------------------------------------------------

fn bench_compiler_overhead(c: &mut Criterion) {
    let n = family_rows();
    let replicates = bootstrap();
    let ctx = ctx();
    let data = tabular(n);
    let query = AverageEffectQuery::binary_ate(v(0), v(1));
    // Columns are `t`, `y`, `z`: adjusting for `z` is the backdoor set of the study's graph.
    let estimand =
        IdentifiedEstimand::backdoor("backdoor.adjustment", Arc::from([v(2)]), ExprId::from_raw(0));
    let estimator = PropensityWeighting::new().with_bootstrap_replicates(replicates);
    let spec = PropensityWeighting::new().with_bootstrap_replicates(replicates);
    let study = Study::tabular(data.clone())
        .graph(dag())
        .average_effect(query.clone())
        .estimator(spec)
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let prepared = study.prepare(&ctx).unwrap();

    let mut group = c.benchmark_group("compiler_overhead");
    group.sample_size(10);
    group.bench_function(format!("raw_prepare/n_{n}"), |b| {
        b.iter(|| black_box(estimator.prepare(&data, &estimand, &query).unwrap()));
    });
    let raw_prepared = estimator.prepare(&data, &estimand, &query).unwrap();
    group.bench_function(format!("raw_fit_bootstrap{replicates}/n_{n}"), |b| {
        let mut workspace = PropensityEstimationWorkspace::default();
        black_box(
            estimator.fit(&raw_prepared, &mut workspace, &ctx, AssumptionSet::new()).unwrap(),
        );
        b.iter(|| {
            let effect = estimator
                .fit(black_box(&raw_prepared), &mut workspace, &ctx, AssumptionSet::new())
                .unwrap();
            black_box(effect.se_bootstrap());
        });
    });
    group.bench_function(format!("compiled_compile/n_{n}"), |b| {
        b.iter(|| black_box(study.compile(&ctx).unwrap().lowered().is_some()));
    });
    group.bench_function(format!("compiled_prepare/n_{n}"), |b| {
        b.iter(|| black_box(study.prepare(&ctx).unwrap().inspect().is_ok()));
    });
    group.bench_function(format!("compiled_estimate_prepared/n_{n}"), |b| {
        b.iter(|| black_box(prepared.estimate(&data, &ctx).unwrap().performance.wall_time_ns));
    });
    group.bench_function(format!("compiled_estimate_retained/n_{n}"), |b| {
        b.iter(|| black_box(prepared.estimate_retained(&ctx).unwrap().performance.wall_time_ns));
    });
    group.bench_function(format!("compiled_study_run/n_{n}"), |b| {
        b.iter(|| black_box(study.run(&ctx).unwrap().performance.wall_time_ns));
    });
    group.bench_function(format!("compiled_execution_run/n_{n}"), |b| {
        b.iter(|| {
            black_box(CompiledExecution::run(&study, &ctx).unwrap().result().performance.cancelled)
        });
    });
    group.finish();

    let raw_started = Instant::now();
    let mut workspace = PropensityEstimationWorkspace::default();
    black_box(estimator.fit(&raw_prepared, &mut workspace, &ctx, AssumptionSet::new()).unwrap());
    let raw_elapsed = raw_started.elapsed();
    let compiled_started = Instant::now();
    black_box(study.run(&ctx).unwrap());
    eprintln!(
        "compiler_overhead n={n} bootstrap={replicates} raw_fit={raw_elapsed:?} compiled_run={:?}",
        compiled_started.elapsed()
    );
}

criterion_group!(
    benches,
    bench_user_path,
    bench_recipe_resolution,
    bench_route_families,
    bench_replicate_loops,
    bench_compiler_overhead
);
criterion_main!(benches);
