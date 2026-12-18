//! Compiler-route timing and allocator probe. Run against the same development
//! bench profile and workload inputs on both revisions.
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::ResponseFunctional;
use antecedent::ResponseQuery;
use antecedent::discovery::{
    GraphPosterior, GraphPosteriorAtomKind, InferenceDiagnostics, SamplingSummary,
};
use antecedent::graph::{Admg, Pag};
use antecedent::io::compiled_study;
use antecedent::io::{DagWire, dag_from_wire};
use antecedent::prelude::*;
use antecedent_io::longitudinal_history_digest;
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

struct Meter;
static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn allocated(size: usize) {
    CALLS.fetch_add(1, Relaxed);
    BYTES.fetch_add(size, Relaxed);
    let live = LIVE.fetch_add(size, Relaxed) + size;
    PEAK.fetch_max(live, Relaxed);
}

// SAFETY: Each allocation and deallocation uses System with the original
// layout. Accounting uses only atomics and records only successful allocations.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            allocated(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            allocated(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let ptr = unsafe { System.realloc(ptr, layout, size) };
        if !ptr.is_null() {
            LIVE.fetch_sub(layout.size(), Relaxed);
            allocated(size);
        }
        ptr
    }
}

#[global_allocator]
static ALLOCATOR: Meter = Meter;

fn measure<T>(name: &str, check: impl Fn(&T), run: impl Fn() -> T) {
    check(&run());
    let mut time_ns = [0; 9];
    let mut allocated_bytes = [0; 9];
    let mut allocations = [0; 9];
    let mut peak_extra = [0; 9];
    for i in 0..time_ns.len() {
        let calls = CALLS.load(Relaxed);
        let bytes = BYTES.load(Relaxed);
        let live = LIVE.load(Relaxed);
        PEAK.store(live, Relaxed);
        let start = Instant::now();
        let value = black_box(run());
        time_ns[i] = start.elapsed().as_nanos();
        allocated_bytes[i] = BYTES.load(Relaxed) - bytes;
        allocations[i] = CALLS.load(Relaxed) - calls;
        peak_extra[i] = PEAK.load(Relaxed).saturating_sub(live);
        check(&value);
    }
    println!(
        "{name}, time_ns={time_ns:?}, allocations={allocations:?}, allocated_bytes={allocated_bytes:?}, peak_extra_live_bytes={peak_extra:?}"
    );
}

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn node(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn data(rows: usize, columns: usize) -> TabularData {
    let names: Vec<_> = (0..columns).map(|i| format!("v{i}")).collect();
    let values: Vec<Vec<f64>> = (0..columns)
        .map(|column| {
            (0..rows)
                .map(|row| match column {
                    0 => f64::from(row % 2 == 0),
                    1 => 2.0 * f64::from(row % 2 == 0) + (row as f64 * 0.39).sin(),
                    _ => (row as f64 * (column as f64 * 0.17)).sin(),
                })
                .collect()
        })
        .collect();
    TabularData::from_f64_columns(
        names.iter().zip(&values).map(|(name, values)| (name.as_str(), values.as_slice())),
    )
    .unwrap()
}

fn confounders(width: u32) -> Vec<(u32, u32)> {
    let mut edges = vec![(0, 1)];
    for i in 2..width {
        edges.extend([(i, 0), (i, 1)]);
    }
    edges
}

fn dag(width: u32) -> Dag {
    let mut graph = Dag::with_variables(width);
    for (from, to) in confounders(width) {
        graph.insert_directed(node(from), node(to)).unwrap();
    }
    graph
}

fn study(
    data: TabularData,
    graph: impl antecedent::IntoGraphInput,
    query: impl Into<CausalQuery>,
) -> Study {
    Study::tabular(data)
        .graph(graph)
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

#[allow(
    clippy::too_many_lines,
    reason = "a linear script of independent probes sharing one context; splitting it would obscure it"
)]
fn main() {
    let ctx = ExecutionContext::production(31, 1);
    let ate = AverageEffectQuery::binary_ate(v(0), v(1));

    let linear = study(data(100_000, 32), dag(32), ate.clone());
    measure(
        "resident_linear_100000x32",
        |plan| {
            let plan: &antecedent::planner::PhysicalExecutionPlan = plan;
            assert!(plan.compiled_linear_program().is_some());
        },
        || linear.compile(&ctx).unwrap(),
    );

    let batch = BatchStudy::new(data(256, 8), dag(8))
        .estimator(EstimatorId::Aipw)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0);
    let queries = vec![ate.clone(); 16];
    measure(
        "aipw_batch_deferred_16",
        |plan: &PreparedBatch| assert_eq!(plan.plans().len(), queries.len()),
        || batch.prepare_deferred(&queries, &ctx).unwrap(),
    );

    let complete = (0..4)
        .flat_map(|i| (0..4).filter(move |&j| i != j).map(move |j| 1_u64 << (4 * i + j)))
        .sum::<u64>();
    for samples in [1, 64] {
        let posterior = GraphPosterior::from_atoms(
            4,
            vec![1.0 / samples as f64; samples],
            vec![complete; samples],
            vec![0.0; 16],
            vec![0.0; 16],
            SamplingSummary {
                ess: samples as f64,
                diagnostics: InferenceDiagnostics::analytic("compiler_probe"),
                rejected_invalid: 0,
            },
        )
        .unwrap()
        .with_atom_kind(GraphPosteriorAtomKind::Cpdag);
        let posterior = Study::tabular(data(256, 4))
            .graph_posterior(posterior)
            .query(ate.clone())
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap();
        measure(
            &format!("cpdag_posterior_{samples}_samples_one_structure"),
            |plan: &antecedent::planner::PhysicalExecutionPlan| assert!(plan.lowered().is_some()),
            || posterior.compile(&ctx).unwrap(),
        );
    }

    let mut pag = Pag::with_variables(256);
    pag.insert_directed(node(0), node(1)).unwrap();
    for i in 2..255 {
        pag.insert_directed(node(i), node(i + 1)).unwrap();
    }
    let pag = study(data(64, 256), pag, ate.clone());
    measure(
        "static_pag_256_nodes",
        |plan: &antecedent::planner::PhysicalExecutionPlan| assert!(plan.lowered().is_some()),
        || pag.compile(&ctx).unwrap(),
    );

    let wire =
        DagWire { node_count: 4096, edges: (0..4095).rev().map(|from| (from, from + 1)).collect() };
    measure(
        "dag_wire_reverse_chain_4096_nodes",
        |graph: &Dag| assert_eq!(graph.edges().count(), 4095),
        || dag_from_wire(&wire).unwrap(),
    );

    let subject_ids: Vec<_> = (0..20_000).map(|i| format!("s{i}")).collect();
    let actions: Vec<_> = (0..160_000).map(|i| i % 2 == 0).collect();
    let probabilities: Vec<_> =
        (0..160_000).map(|i| 0.25 + 0.5 * f64::from(i % 31) / 30.0).collect();
    let history =
        || longitudinal_history_digest(8, &subject_ids, &actions, &probabilities).unwrap();
    let expected = history();
    println!("longitudinal_history_digest={expected}");
    measure("longitudinal_history_20000x8", |value| assert_eq!(value, &expected), history);

    let portable = study(data(512, 8), dag(8), ate).prepare(&ctx).unwrap();
    let result = portable.estimate_retained(&ctx).unwrap();
    let save = || portable.save_compiled_study(&result, &ctx, None).unwrap();
    let saved = save();
    println!("portable_study_identity={}", saved.expected_identity);
    measure(
        "portable_study_save_512x8",
        |value: &compiled_study::WrittenStudy| assert_eq!(value, &saved),
        save,
    );
    measure(
        "portable_study_open_512x8",
        |opened: &compiled_study::OpenedStudy| assert!(opened.resumable),
        || compiled_study::open(&saved.bytes, &saved.expected_identity, &|_| None, false).unwrap(),
    );

    let mut admg = Admg::with_variables(128);
    admg.insert_directed(node(0), node(1)).unwrap();
    for i in 2..127 {
        admg.insert_directed(node(i), node(i + 1)).unwrap();
    }
    let response = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: v(1),
        interventions: Arc::from([Intervention::set(v(0), Value::f64(1.0))]),
    });
    let mixed = study(data(64, 128), admg, response);
    measure(
        "mixed_latent_free_response_128_nodes",
        |plan: &antecedent::planner::PhysicalExecutionPlan| assert!(plan.lowered().is_some()),
        || mixed.compile(&ctx).unwrap(),
    );
}
