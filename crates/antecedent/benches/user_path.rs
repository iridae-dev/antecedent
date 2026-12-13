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
//! * `user_path_refutation/<route>/<full|cheap>/n_<rows>/threads_<t>`: one analysis per route at
//!   library defaults (default inference configuration, default replicate counts) with the Full
//!   and the Cheap refutation suite, at the base row count of the route's measurement test. A
//!   route's latency to the user includes its refutation, so the `user_path_*` jobs above, which
//!   skip refutation, do not bound it. `scripts/record_user_path_refutation.py` re-records the
//!   baseline of this group. Under `--test` the row count is capped at a toy size.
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
    AssociationQuery, BayesianConfig, CompiledExecution, InferenceMode, InterferenceSpec,
    RefuteSuite, Study,
};
use antecedent_core::{
    AssignmentDesign, AssociationFunctional, AssociationOutcome, AssumptionSet, AttributeQuery,
    AttributeTarget, AverageEffectQuery, CausalQuery, ChangeAttributionQuery, ChangeEstimator,
    ChangeMeasure, ContinuousDomain, CounterfactualQuery, DerivativeWeighting, ExecutionContext,
    ExposureLevel, ExposureMapping, GridSpec, InterferenceFunctional, InterferenceQuery,
    Intervention, Lag, MediationContrast, MediationQuery, PathSpecificEffectQuery,
    PopulationSelector, ResponseFunctional, ResponseQuery, TemporalEffectQuery, TemporalPolicy,
    Value, VariableId,
};
use antecedent_data::{NetworkData, NetworkEdge, TabularData, TimeSeriesData};
use antecedent_discovery::set_edge;
use antecedent_estimate::{PropensityEstimationWorkspace, PropensityWeighting};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_graph::{Admg, Cpdag, Dag, DenseNodeId, TemporalDag, ensure_lagged};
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
    let effect = result.estimate().as_effect().unwrap();
    let mut digest = antecedent_core::CanonicalWriter::new("antecedent.bench.user_path");
    digest.real(effect.ate).real(effect.se_analytic()).presence(effect.se_bootstrap().is_some());
    if let Some(se) = effect.se_bootstrap() {
        digest.real(se);
    }
    digest.presence(effect.scores.influence.is_some());
    if let Some(values) = &effect.scores.influence {
        digest.reals(values);
    }
    digest.text(&format!("{:?}", effect.uncertainty.bootstrap));
    eprintln!(
        "USER_PATH_BITS {name} rows={} threads={} digest={}",
        job_n(),
        ctx.parallelism.max_threads.get(),
        antecedent_core::SemanticDigest::from_bytes(digest.finish())
    );
    eprintln!("USER_PATH_ASSURANCE {name} would_refuse={:?}", result.would_refuse());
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

fn report_mixture(result: &antecedent::StudyResult) {
    use antecedent_core::ResponseValue;

    let mixture = result.structural_response.as_ref().expect("graph mixture retains its atoms");
    assert!(!mixture.atoms.is_empty());
    let mut digest = antecedent_core::CanonicalWriter::new("antecedent.bench.graph_mixture");
    digest.reals(&[
        mixture.identified_mass,
        mixture.unidentified_mass,
        mixture.unevaluable_mass,
        mixture.subsampled_out_mass,
    ]);
    // This ATE fixture may have no scalar summary. Check the actual per-graph values as well.
    for atom in &mixture.atoms {
        digest.word(atom.graph_key).real(atom.weight).presence(atom.value.is_some());
        if let Some(value) = &atom.value {
            let ResponseValue::Scalar(value) = value else {
                panic!("unexpected graph-mixture response shape: {value:?}");
            };
            digest.real(*value);
        }
    }
    digest.text(&format!("{mixture:?}"));
    eprintln!(
        "USER_PATH_STRUCTURE_BITS graph_posterior_mixture digest={}",
        antecedent_core::SemanticDigest::from_bytes(digest.finish())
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
    let mixture_result = mixture.run(&ctx).unwrap();
    report("graph_posterior_mixture", &ctx, &mixture_result);
    report_mixture(&mixture_result);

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
        PopulationSelector::TimeRange { start: 0, end: half },
        PopulationSelector::TimeRange { start: half, end: n },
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
            estimator
                .fit_kernel(&raw_prepared, &mut workspace, &ctx, AssumptionSet::new())
                .unwrap(),
        );
        b.iter(|| {
            let effect = estimator
                .fit_kernel(black_box(&raw_prepared), &mut workspace, &ctx, AssumptionSet::new())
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
    black_box(
        estimator.fit_kernel(&raw_prepared, &mut workspace, &ctx, AssumptionSet::new()).unwrap(),
    );
    let raw_elapsed = raw_started.elapsed();
    let compiled_started = Instant::now();
    black_box(study.run(&ctx).unwrap());
    eprintln!(
        "compiler_overhead n={n} bootstrap={replicates} raw_fit={raw_elapsed:?} compiled_run={:?}",
        compiled_started.elapsed()
    );
}

// ---------------------------------------------------------------------------------------------
// Analyses at library defaults, with refutation
// ---------------------------------------------------------------------------------------------

/// Rows of a `--test` smoke of a refutation job: the build is exercised, not the cost.
const REFUTATION_SMOKE_ROWS: usize = 1000;
const COUNTERFACTUAL_REFUTATION_SMOKE_ROWS: usize = 64;

/// Rows dropped from the head of a simulated series, so its lagged terms are populated.
const SERIES_BURN: usize = 10;

fn smoke_run() -> bool {
    std::env::args().any(|arg| arg == "--test")
}

/// Row count of a refutation job: the base grid point of the route's measurement test, or a toy
/// size under `--test`.
fn refutation_rows(route: &RefutationRoute) -> usize {
    if !smoke_run() {
        return route.rows;
    }
    // The full counterfactual suite refits a model of the observed units for
    // each refutation. Keep that setup bounded during the smoke test.
    let limit = match route.name {
        "counterfactual_bayesian" | "counterfactual_class_bayesian" => {
            COUNTERFACTUAL_REFUTATION_SMOKE_ROWS
        }
        _ => REFUTATION_SMOKE_ROWS,
    };
    route.rows.min(limit)
}

/// `n` standard-normal draws of the stream keyed by `seed`. The seed is scrambled first: the
/// stream state is `seed | 1`, so consecutive integers would replay one stream.
fn normals(seed: u64, n: usize) -> Vec<f64> {
    let mut stream = Stream(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    (0..n).map(|_| stream.normal()).collect()
}

fn coin(stream: &mut Stream, p: f64) -> f64 {
    if stream.uniform() < p { 1.0 } else { 0.0 }
}

fn table_of(columns: &[(&str, &[f64])]) -> TabularData {
    TabularData::from_f64_columns(columns.iter().copied()).unwrap()
}

fn dag_of(nodes: u32, edges: &[(u32, u32)]) -> Dag {
    let mut graph = Dag::with_variables(nodes);
    for &(from, to) in edges {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    graph
}

/// The default Bayesian configuration of the facade (Python `Bayesian()`).
fn default_bayesian() -> InferenceMode {
    InferenceMode::Bayesian(BayesianConfig::laplace())
}

fn response(functional: ResponseFunctional) -> CausalQuery {
    CausalQuery::Response(ResponseQuery::new(functional))
}

/// Columns `a`, `x`, `y`: `X ~ N(0,1)`, `A = 0.5 X + N(0,1)`, `Y = 5 + 2 sin A + X + N(0,1)`.
fn average_derivative_study(n: usize, suite: RefuteSuite) -> Study {
    let (ex, ea, ey) = (normals(1, n), normals(2, n), normals(3, n));
    let a: Vec<f64> = (0..n).map(|i| 0.5 * ex[i] + ea[i]).collect();
    let y: Vec<f64> = (0..n).map(|i| 5.0 + 2.0 * a[i].sin() + ex[i] + ey[i]).collect();
    Study::tabular(table_of(&[("a", &a), ("x", &ex), ("y", &y)]))
        .graph(dag_of(3, &[(1, 0), (1, 2), (0, 2)]))
        .query(response(ResponseFunctional::AverageDerivative {
            outcome: v(2),
            treatment: v(0),
            weighting: DerivativeWeighting::Observed,
        }))
        .inference(default_bayesian())
        .refute(suite)
        .build()
        .unwrap()
}

/// Columns `a1, a2, x, y1, y2`, `x` confounding both treatments; the derivative of
/// `(y1, y2)` along `(1, 2)` at `(0.5, 0)`.
fn directional_derivative_study(n: usize, suite: RefuteSuite) -> Study {
    let (ex, e1, e2, n1, n2) =
        (normals(11, n), normals(12, n), normals(13, n), normals(14, n), normals(15, n));
    let a1: Vec<f64> = (0..n).map(|i| 0.5 * ex[i] + e1[i]).collect();
    let a2: Vec<f64> = (0..n).map(|i| 0.3 * ex[i] + e2[i]).collect();
    let y1: Vec<f64> = (0..n)
        .map(|i| 1.0 + 1.5 * a1[i] + 0.5 * a1[i] * a1[i] - 0.5 * a2[i] + ex[i] + n1[i])
        .collect();
    let y2: Vec<f64> = (0..n).map(|i| 0.25 * a1[i] + 1.5 * a2[i] + 0.5 * ex[i] + n2[i]).collect();
    Study::tabular(table_of(&[("a1", &a1), ("a2", &a2), ("x", &ex), ("y1", &y1), ("y2", &y2)]))
        .graph(dag_of(5, &[(2, 0), (2, 1), (2, 3), (2, 4), (0, 3), (0, 4), (1, 3), (1, 4)]))
        .query(response(ResponseFunctional::DirectionalDerivative {
            outcomes: Arc::from([v(3), v(4)]),
            treatments: Arc::from([v(0), v(1)]),
            at: Arc::from([0.5, 0.0]),
            direction: Arc::from([1.0, 2.0]),
        }))
        .inference(default_bayesian())
        .refute(suite)
        .build()
        .unwrap()
}

/// `rows + burn` iid normal draws of stream `stream`, and `values` `k` steps before row `s`.
fn lagged(values: &[f64], s: usize, k: usize) -> f64 {
    s.checked_sub(k).map_or(0.0, |i| values[i])
}

fn trimmed_series(columns: &[(&str, &[f64])]) -> TimeSeriesData {
    let trimmed: Vec<(&str, &[f64])> =
        columns.iter().map(|(name, values)| (*name, &values[SERIES_BURN..])).collect();
    TimeSeriesData::from_f64_columns(trimmed, 1).unwrap()
}

/// A temporal graph from `((variable, lag), (variable, lag))` edges.
type LaggedEdge = ((u32, u32), (u32, u32));

fn temporal_dag_of(edges: &[LaggedEdge]) -> TemporalDag {
    let mut graph = TemporalDag::empty();
    for &((from, from_lag), (to, to_lag)) in edges {
        let a = ensure_lagged(&mut graph, v(from), Lag::from_raw(from_lag)).unwrap();
        let b = ensure_lagged(&mut graph, v(to), Lag::from_raw(to_lag)).unwrap();
        graph.insert_directed(a, b).unwrap();
    }
    graph
}

/// Columns `t, y, z, w`: `z = e`, `w = .4 z + e`, `t = .5 z + .4 w + e`,
/// `y(t) = 1 + 2 t(t-1) + .8 z(t-1) + e`; the lag-1 pulse.
fn pulse_window_study(n: usize, suite: RefuteSuite) -> Study {
    let rows = n + SERIES_BURN;
    let (z, ew, et, ey) =
        (normals(21, rows), normals(22, rows), normals(23, rows), normals(24, rows));
    let w: Vec<f64> = (0..rows).map(|s| 0.4 * z[s] + ew[s]).collect();
    let t: Vec<f64> = (0..rows).map(|s| 0.5 * z[s] + 0.4 * w[s] + et[s]).collect();
    let y: Vec<f64> =
        (0..rows).map(|s| 1.0 + 2.0 * lagged(&t, s, 1) + 0.8 * lagged(&z, s, 1) + ey[s]).collect();
    let pulse = TemporalEffectQuery::pulse(v(0), v(1), 1.0)
        .with_policy(TemporalPolicy::pulse(-1))
        .with_horizon_steps(1)
        .with_max_history_lag(Some(1));
    Study::series(trimmed_series(&[("t", &t), ("y", &y), ("z", &z), ("w", &w)]))
        .graph(temporal_dag_of(&[
            ((2, 1), (0, 1)),
            ((3, 1), (0, 1)),
            ((0, 1), (1, 0)),
            ((2, 1), (1, 0)),
        ]))
        .query(CausalQuery::TemporalEffect(pulse))
        .inference(default_bayesian())
        .refute(suite)
        .build()
        .unwrap()
}

/// Columns `t, m, y`: `m(t) = .8 t(t-1) + .4 e`, `y(t) = .25 t(t-1) + .55 m(t) + .4 e`; the
/// mediated contrast at horizon 1.
fn temporal_mediation_study(n: usize, suite: RefuteSuite) -> Study {
    let rows = n + SERIES_BURN;
    let (t, em, ey) = (normals(31, rows), normals(32, rows), normals(33, rows));
    let m: Vec<f64> = (0..rows).map(|s| 0.8 * lagged(&t, s, 1) + 0.4 * em[s]).collect();
    let y: Vec<f64> =
        (0..rows).map(|s| 0.25 * lagged(&t, s, 1) + 0.55 * m[s] + 0.4 * ey[s]).collect();
    let query = MediationQuery::binary(v(0), v(2), [v(1)], MediationContrast::Mediated)
        .with_horizons(vec![1])
        .unwrap();
    Study::series(trimmed_series(&[("t", &t), ("m", &m), ("y", &y)]))
        .graph(temporal_dag_of(&[((0, 1), (1, 0)), ((0, 1), (2, 0)), ((1, 0), (2, 0))]))
        .query(CausalQuery::Mediation(query))
        .inference(default_bayesian())
        .refute(suite)
        .build()
        .unwrap()
}

/// Columns `z, a, b, y`: `y = 0.8 a + 0.5 b + 0.6 a b + z + e`; `do(a = 1)` against `do(a = 0)`.
fn counterfactual_data(n: usize) -> TabularData {
    let mut stream = Stream(0x51F1_5EED);
    let (mut z, mut a, mut b, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        z[i] = stream.normal();
        a[i] = coin(&mut stream, 1.0 / (1.0 + (-0.5 * z[i]).exp()));
        b[i] = coin(&mut stream, 0.5);
        y[i] = 0.8 * a[i] + 0.5 * b[i] + 0.6 * a[i] * b[i] + z[i] + stream.normal();
    }
    table_of(&[("z", &z), ("a", &a), ("b", &b), ("y", &y)])
}

fn counterfactual_query() -> CausalQuery {
    CausalQuery::Counterfactual(
        CounterfactualQuery::new(v(3), Arc::from([Intervention::set(v(1), Value::f64(1.0))]))
            .with_control_level(0.0),
    )
}

const COUNTERFACTUAL_EDGES: [(u32, u32); 4] = [(0, 1), (0, 3), (1, 3), (2, 3)];

fn counterfactual_study(n: usize, suite: RefuteSuite) -> Study {
    Study::tabular(counterfactual_data(n))
        .graph(dag_of(4, &COUNTERFACTUAL_EDGES))
        .query(counterfactual_query())
        .inference(default_bayesian())
        .refute(suite)
        .build()
        .unwrap()
}

/// The same law on a fully oriented CPDAG (one completion), the class route of the query.
fn counterfactual_class_study(n: usize, suite: RefuteSuite) -> Study {
    let mut graph = Cpdag::with_variables(4);
    for (from, to) in COUNTERFACTUAL_EDGES {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    Study::tabular(counterfactual_data(n))
        .graph(graph)
        .query(counterfactual_query())
        .inference(default_bayesian())
        .refute(suite)
        .build()
        .unwrap()
}

fn exposure_contrast(from: (f64, f64), to: (f64, f64)) -> InterferenceFunctional {
    InterferenceFunctional::ExposureContrast {
        outcome: v(0),
        from: ExposureLevel { own: from.0, neighbors: from.1 },
        to: ExposureLevel { own: to.0, neighbors: to.1 },
    }
}

fn interference_study(
    units: TabularData,
    query: InterferenceQuery,
    edges: Vec<NetworkEdge>,
    assignment: Vec<bool>,
    suite: RefuteSuite,
) -> Study {
    let network = NetworkData::try_new(units.clone(), edges).unwrap();
    Study::tabular(units)
        .graph(Dag::with_variables(1))
        .query(CausalQuery::Interference(query))
        .interference(InterferenceSpec { network, assignment: Arc::from(assignment) })
        .refute(suite)
        .build()
        .unwrap()
}

/// Bernoulli(1/2) assignment on a ring of `n` units, fixed potential outcomes
/// `y(own, k) = alpha + 2 own + 0.5 k`: the Horvitz-Thompson and Hajek exposure contrast.
fn interference_ring_study(n: usize, suite: RefuteSuite) -> Study {
    let mut stream = Stream(0x1F7E_A1FA);
    let alpha: Vec<f64> =
        (0..n).map(|i| 1.0 + 0.5 * (i as f64).sin() + 0.5 * stream.normal()).collect();
    let assignment: Vec<bool> = (0..n).map(|_| stream.uniform() < 0.5).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let k = usize::from(assignment[(i + 1) % n]) + usize::from(assignment[(i + n - 1) % n]);
            alpha[i] + 2.0 * f64::from(u8::from(assignment[i])) + 0.5 * k as f64
        })
        .collect();
    let edges = (0..n as u64)
        .flat_map(|i| {
            let n = n as u64;
            [NetworkEdge::new((i + 1) % n, i, 1.0), NetworkEdge::new((i + n - 1) % n, i, 1.0)]
        })
        .collect();
    let query = InterferenceQuery::new(
        AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) },
        ExposureMapping::NeighborCount,
        exposure_contrast((0.0, 0.0), (1.0, 0.0)),
    );
    interference_study(table_of(&[("y", &y)]), query, edges, assignment, suite)
}

/// Complete randomization of `n` two-unit clusters, effect 3: the cluster Neyman total effect.
fn interference_cluster_study(clusters: usize, suite: RefuteSuite) -> Study {
    let mut stream = Stream(0xC1A5_7E25);
    let mut order: Vec<usize> = (0..clusters).collect();
    for i in (1..clusters).rev() {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "The uniform draw is in [0, 1) and the sampled index is bounded by the fixture size."
        )]
        let j = ((stream.uniform() * (i + 1) as f64) as usize).min(i);
        order.swap(i, j);
    }
    let mut treated = vec![false; clusters];
    for &cluster in &order[..clusters / 2] {
        treated[cluster] = true;
    }
    let (mut y, mut assignment) = (Vec::new(), Vec::new());
    for &arm in &treated {
        let alpha = stream.normal();
        for _ in 0..2 {
            y.push(alpha + 0.5 * stream.normal() + 3.0 * f64::from(u8::from(arm)));
            assignment.push(arm);
        }
    }
    let labels: Vec<u32> = (0..2 * clusters).map(|unit| u32::try_from(unit / 2).unwrap()).collect();
    let edges = (0..clusters as u64)
        .flat_map(|c| {
            [NetworkEdge::new(2 * c, 2 * c + 1, 1.0), NetworkEdge::new(2 * c + 1, 2 * c, 1.0)]
        })
        .collect();
    let query = InterferenceQuery::new(
        AssignmentDesign::ClusterRandomization {
            clusters: Arc::from(labels),
            treated_clusters: clusters / 2,
        },
        ExposureMapping::NeighborFraction,
        exposure_contrast((0.0, 0.0), (1.0, 1.0)),
    );
    interference_study(table_of(&[("y", &y)]), query, edges, assignment, suite)
}

/// Columns `t, m, y` with a latent `u`: `t ~ Bern(.3 + .4 u)`, `m ~ Bern(.2 + .6 t)`,
/// `y ~ Bern(.1 + .4 m + .3 u)`; the front-door ADMG `t -> m -> y`, `t <-> y`.
fn front_door_table(n: usize) -> TabularData {
    let mut stream = Stream(0xF20D_0001);
    let (mut t, mut m, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let latent = coin(&mut stream, 0.5);
        t[i] = coin(&mut stream, 0.3 + 0.4 * latent);
        m[i] = coin(&mut stream, 0.2 + 0.6 * t[i]);
        y[i] = coin(&mut stream, 0.1 + 0.4 * m[i] + 0.3 * latent);
    }
    table_of(&[("t", &t), ("m", &m), ("y", &y)])
}

fn front_door_admg() -> Admg {
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
    graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    graph
}

fn front_door_curve_study(inference: InferenceMode, n: usize, suite: RefuteSuite) -> Study {
    Study::tabular(front_door_table(n))
        .graph(front_door_admg())
        .query(response(ResponseFunctional::MeanCurve {
            outcome: v(2),
            treatment: ContinuousDomain::new(v(0), GridSpec::Values(vec![0.0, 1.0].into())),
        }))
        .inference(inference)
        .refute(suite)
        .build()
        .unwrap()
}

/// The average effect of `t` on `y` over the front-door ADMG: the general identification
/// functional.
fn admg_functional_study(inference: InferenceMode, n: usize, suite: RefuteSuite) -> Study {
    Study::tabular(front_door_table(n))
        .graph(front_door_admg())
        .query(CausalQuery::AverageEffect(AverageEffectQuery::binary_ate(v(0), v(2))))
        .inference(inference)
        .refute(suite)
        .build()
        .unwrap()
}

/// Columns `t, m, y` binary on `t -> m -> y`, `t -> y`: the effect of `t` on `y` along the path
/// through `m`.
fn path_specific_study(inference: InferenceMode, n: usize, suite: RefuteSuite) -> Study {
    let mut stream = Stream(0x9A7E_0001);
    let (mut t, mut m, mut y) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        t[i] = coin(&mut stream, 0.5);
        m[i] = coin(&mut stream, 0.3 + 0.4 * t[i]);
        y[i] = coin(&mut stream, 0.2 + 0.3 * t[i] + 0.3 * m[i]);
    }
    Study::tabular(table_of(&[("t", &t), ("m", &m), ("y", &y)]))
        .graph(dag_of(3, &[(0, 1), (0, 2), (1, 2)]))
        .query(CausalQuery::PathSpecific(
            PathSpecificEffectQuery::binary(v(0), v(2)).with_path_nodes(vec![v(1)]),
        ))
        .inference(inference)
        .refute(suite)
        .build()
        .unwrap()
}

/// One analysis at library defaults per route; `rows` is the base grid point of the route's
/// measurement test (`n` for tabular and series data, clusters for the cluster design).
struct RefutationRoute {
    name: &'static str,
    rows: usize,
    build: fn(usize, RefuteSuite) -> Study,
    /// Exposure-probability work ceiling, for the interference routes whose Full suite quotes
    /// more than the default ceiling at their measurement size (as the measurement tests do).
    work_limit: Option<u64>,
}

impl RefutationRoute {
    fn context(&self) -> ExecutionContext {
        let base = ctx();
        self.work_limit
            .map_or_else(|| base.clone(), |limit| base.with_exposure_probability_work_limit(limit))
    }
}

const EXPOSURE_WORK: u64 = 64_000_000_000;

fn refutation_routes() -> Vec<RefutationRoute> {
    vec![
        RefutationRoute {
            name: "average_derivative_bayesian",
            rows: 1000,
            build: average_derivative_study,
            work_limit: None,
        },
        RefutationRoute {
            name: "directional_derivative_bayesian",
            rows: 1000,
            build: directional_derivative_study,
            work_limit: None,
        },
        RefutationRoute {
            name: "pulse_window_bayesian",
            rows: 160,
            build: pulse_window_study,
            work_limit: None,
        },
        RefutationRoute {
            name: "temporal_mediation_bayesian",
            rows: 800,
            build: temporal_mediation_study,
            work_limit: None,
        },
        RefutationRoute {
            name: "counterfactual_bayesian",
            rows: 2500,
            build: counterfactual_study,
            work_limit: None,
        },
        RefutationRoute {
            name: "counterfactual_class_bayesian",
            rows: 2500,
            build: counterfactual_class_study,
            work_limit: None,
        },
        RefutationRoute {
            name: "interference_ht_hajek",
            rows: 400,
            build: interference_ring_study,
            work_limit: Some(EXPOSURE_WORK),
        },
        RefutationRoute {
            name: "interference_cluster_neyman",
            rows: 200,
            build: interference_cluster_study,
            work_limit: Some(EXPOSURE_WORK),
        },
        RefutationRoute {
            name: "front_door_curve_bayesian",
            rows: 1400,
            build: |n, suite| front_door_curve_study(default_bayesian(), n, suite),
            work_limit: None,
        },
        RefutationRoute {
            name: "front_door_curve_frequentist",
            rows: 1400,
            build: |n, suite| front_door_curve_study(InferenceMode::Frequentist, n, suite),
            work_limit: None,
        },
        RefutationRoute {
            name: "admg_functional_bayesian",
            rows: 1000,
            build: |n, suite| admg_functional_study(default_bayesian(), n, suite),
            work_limit: None,
        },
        RefutationRoute {
            name: "admg_functional_frequentist",
            rows: 1000,
            build: |n, suite| admg_functional_study(InferenceMode::Frequentist, n, suite),
            work_limit: None,
        },
        RefutationRoute {
            name: "path_specific_bayesian",
            rows: 15_000,
            build: |n, suite| path_specific_study(default_bayesian(), n, suite),
            work_limit: None,
        },
        RefutationRoute {
            name: "path_specific_frequentist",
            rows: 15_000,
            build: |n, suite| path_specific_study(InferenceMode::Frequentist, n, suite),
            work_limit: None,
        },
    ]
}

/// Build and run one refutation job on a large-stack thread, returning its wall time in
/// nanoseconds and the number of refutation reports, or the failure.
fn try_refutation_run(
    route: &RefutationRoute,
    rows: usize,
    suite: RefuteSuite,
) -> Result<(Option<u64>, usize), String> {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(STACK_BYTES)
            .spawn_scoped(scope, || {
                let study = (route.build)(rows, suite);
                let result = study.run(&route.context()).map_err(|error| error.to_string())?;
                Ok((result.performance.wall_time_ns, result.refutations.len()))
            })
            .unwrap()
            .join()
            .unwrap_or_else(|panic| {
                let text = panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|text| (*text).to_owned()));
                Err(text.unwrap_or_else(|| "panicked".to_owned()))
            })
    })
}

const GROUP: &str = "user_path_refutation";

/// Whether the command-line filter selects the job `id`. Criterion reads the one positional
/// argument as a regular expression; an alternation such as `user_path_refutation/(a|b)` selects
/// the jobs whose id contains one of its alternatives. No filter selects everything.
fn selected(id: &str) -> bool {
    let Some(filter) = std::env::args().skip(1).find(|arg| !arg.starts_with('-')) else {
        return true;
    };
    let inner = filter.rsplit_once('/').map_or(filter.as_str(), |(_, tail)| tail);
    inner
        .trim_matches(|c| c == '(' || c == ')')
        .split('|')
        .any(|alternative| id.contains(alternative))
}

fn bench_user_path_refutation(c: &mut Criterion) {
    let report_ctx = ctx();
    let threads = report_ctx.parallelism.max_threads.get();
    let routes = refutation_routes();
    // One untimed run of every job first: every failure is listed together, and the cost of the
    // job at its defaults is printed beside the refutation count the suite produced.
    let mut failures = Vec::new();
    for route in &routes {
        let rows = refutation_rows(route);
        for (label, suite) in [("full", RefuteSuite::Full), ("cheap", RefuteSuite::Cheap)] {
            let id = format!("{GROUP}/{}/{label}", route.name);
            if !selected(&id) {
                continue;
            }
            match try_refutation_run(route, rows, suite) {
                Ok((wall_ns, refutations)) => eprintln!(
                    "user_path_refutation {}/{label}: n={rows} threads={threads} wall_ns={wall_ns:?} refutations={refutations}",
                    route.name
                ),
                Err(error) => {
                    eprintln!(
                        "user_path_refutation {}/{label}: n={rows} FAILED {error}",
                        route.name
                    );
                    failures.push(format!("{}/{label}: {error}", route.name));
                }
            }
        }
    }
    assert!(failures.is_empty(), "refutation jobs failed:\n{}", failures.join("\n"));
    let mut group = c.benchmark_group("user_path_refutation");
    group.sample_size(10);
    group.warm_up_time(std::time::Duration::from_millis(500));
    group.measurement_time(std::time::Duration::from_secs(5));
    for route in routes {
        let rows = refutation_rows(&route);
        let build = route.build;
        let route_ctx = route.context();
        for (label, suite) in [("full", RefuteSuite::Full), ("cheap", RefuteSuite::Cheap)] {
            let id = format!("{}/{label}/n_{rows}/threads_{threads}", route.name);
            let route_ctx = &route_ctx;
            group.bench_function(&id, |b| {
                b.iter_custom(|iters| {
                    on_large_stack(|| {
                        let study = build(rows, suite);
                        let started = Instant::now();
                        for _ in 0..iters {
                            black_box(study.run(route_ctx).unwrap().performance.wall_time_ns);
                        }
                        started.elapsed()
                    })
                });
            });
        }
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_user_path,
    bench_recipe_resolution,
    bench_route_families,
    bench_replicate_loops,
    bench_compiler_overhead,
    bench_user_path_refutation
);
criterion_main!(benches);
