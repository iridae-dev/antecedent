//! A Parquet table larger than the admission pool: materialization is refused
//! with its quote before reading, and the bounded weighted Gaussian capacity
//! route streams the same file to the summary a resident run returns.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::float_cmp,
    reason = "the streamed summary must equal the resident result bit for bit, so the comparison is exact"
)]

use std::path::PathBuf;

/// Per-thread live and peak byte counts, so concurrent tests do not see each
/// other. Every call forwards to the system allocator unchanged.
#[allow(unsafe_code, reason = "test-only counting allocator that forwards to the system allocator")]
mod counting {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    struct Counting;

    thread_local! {
        // const-initialized: no lazy allocation, so counting cannot recurse.
        static LIVE: Cell<isize> = const { Cell::new(0) };
        static PEAK: Cell<isize> = const { Cell::new(0) };
    }

    fn grow(bytes: usize) {
        let delta = isize::try_from(bytes).unwrap_or(isize::MAX);
        let _ = LIVE.try_with(|live| {
            let now = live.get().saturating_add(delta);
            live.set(now);
            let _ = PEAK.try_with(|peak| {
                if now > peak.get() {
                    peak.set(now);
                }
            });
        });
    }

    fn shrink(bytes: usize) {
        let delta = isize::try_from(bytes).unwrap_or(isize::MAX);
        let _ = LIVE.try_with(|live| live.set(live.get().saturating_sub(delta)));
    }

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            // SAFETY: forwarding to the system allocator with the same layout.
            let ptr = unsafe { System.alloc(layout) };
            if !ptr.is_null() {
                grow(layout.size());
            }
            ptr
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            // SAFETY: forwarding to the system allocator with the same layout.
            let ptr = unsafe { System.alloc_zeroed(layout) };
            if !ptr.is_null() {
                grow(layout.size());
            }
            ptr
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            // SAFETY: `ptr` came from this allocator with this layout.
            let moved = unsafe { System.realloc(ptr, layout, new_size) };
            if !moved.is_null() {
                shrink(layout.size());
                grow(new_size);
            }
            moved
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: `ptr` came from this allocator with this layout.
            unsafe { System.dealloc(ptr, layout) };
            shrink(layout.size());
        }
    }

    #[global_allocator]
    static ALLOCATOR: Counting = Counting;
}

use antecedent::analysis::file_table::{
    CapacityControl, CapacityOptions, FileSourceError, GaussianSummarySpec, MemoryStage,
    ReadOptions, TableFile, TableFileFormat, WriteOptions, summarize_weighted_gaussian,
    write_table_file,
};
use antecedent_core::ExecutionContext;
use antecedent_core::execution::AdmissionPool;
use antecedent_core::execution_facts::OutputRetention;
use antecedent_data::TabularData;
use antecedent_io_core::capacity_account::{ResidentWeightedRows, run_weighted_capacity};

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir()
            .join(format!("antecedent-file-table-{}-{label}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const ROWS: usize = 4_000;

fn columns(missing_row: Option<usize>) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let x1: Vec<f64> = (0..ROWS).map(|i| ((i * 37) % 101) as f64 / 10.0).collect();
    let x2: Vec<f64> = (0..ROWS).map(|i| ((i * 13) % 7) as f64).collect();
    let w: Vec<f64> = (0..ROWS).map(|i| 0.5 + ((i * 11) % 5) as f64 / 4.0).collect();
    let mut y: Vec<f64> = (0..ROWS)
        .map(|i| 1.0 + 2.0 * x1[i] - 0.5 * x2[i] + (((i * 7919) % 97) as f64 - 48.0) / 100.0)
        .collect();
    if let Some(row) = missing_row {
        y[row] = f64::NAN;
    }
    (x1, x2, w, y)
}

fn write(path: &std::path::Path, missing_row: Option<usize>) {
    let (x1, x2, w, y) = columns(missing_row);
    let data = TabularData::from_f64_columns([
        ("x1", &x1[..]),
        ("x2", &x2[..]),
        ("w", &w[..]),
        ("y", &y[..]),
        ("unused", &vec![0.0; ROWS][..]),
    ])
    .unwrap();
    write_table_file(path, TableFileFormat::Parquet, &data, WriteOptions { rows_per_group: 512 })
        .unwrap();
}

fn resident_design(skip: Option<usize>) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (x1, x2, w, y) = columns(None);
    let mut design = Vec::new();
    let mut response = Vec::new();
    let mut weights = Vec::new();
    for row in 0..ROWS {
        if Some(row) == skip {
            continue;
        }
        design.extend_from_slice(&[1.0, x1[row], x2[row]]);
        response.push(y[row]);
        weights.push(w[row]);
    }
    (design, response, weights)
}

/// Independent weighted least squares of `y` on `[1, x1, x2]` over the generated rows (optionally
/// leaving one row out), from the weighted normal equations solved by Gaussian elimination.
#[allow(
    clippy::useless_vec,
    reason = "the test keeps its existing bounded fixture and exact scientific assertions together"
)]
fn weighted_ols_reference(skip: Option<usize>) -> Vec<f64> {
    let (design, response, weights) = resident_design(skip);
    let mut a = vec![vec![0.0_f64; 3]; 3];
    let mut b = vec![0.0_f64; 3];
    for (k, row) in design.chunks(3).enumerate() {
        for r in 0..3 {
            b[r] += weights[k] * row[r] * response[k];
            for c in 0..3 {
                a[r][c] += weights[k] * row[r] * row[c];
            }
        }
    }
    for p in 0..3 {
        let piv = (p..3).max_by(|&u, &v| a[u][p].abs().total_cmp(&a[v][p].abs())).unwrap();
        a.swap(p, piv);
        b.swap(p, piv);
        for r in p + 1..3 {
            let f = a[r][p] / a[p][p];
            for c in p..3 {
                let v = a[p][c];
                a[r][c] -= f * v;
            }
            b[r] -= f * b[p];
        }
    }
    let mut x = vec![0.0; 3];
    for r in (0..3).rev() {
        x[r] = (b[r] - (r + 1..3).map(|c| a[r][c] * x[c]).sum::<f64>()) / a[r][r];
    }
    x
}

fn spec() -> GaussianSummarySpec {
    let mut spec = GaussianSummarySpec::new(vec!["x1".into(), "x2".into()], "y");
    spec.weight = Some("w".into());
    spec
}

#[test]
#[allow(
    clippy::redundant_closure_for_method_calls,
    reason = "the test keeps its existing bounded fixture and exact scientific assertions together"
)]
fn a_table_above_the_pool_is_refused_resident_and_streamed_as_a_summary() {
    antecedent::evidence_unit!("capability", "associational.file_weighted_gaussian");
    let scratch = Scratch::new("stream");
    let path = scratch.0.join("rows.parquet");
    write(&path, None);
    let table = TableFile::open(&path).unwrap();
    let options = CapacityOptions::new(256, 1 << 20, OutputRetention::SummaryOnly);

    let plan =
        table.plan_columns(&["x1", "x2", "w", "y"], ReadOptions::with_chunk_rows(256)).unwrap();
    let quote = table.quote(&plan).unwrap().unwrap();
    let chunk = plan.chunk_quote().unwrap().total_bytes();
    let budget = 4 * chunk + 65_536;
    assert!(budget < quote.total_bytes(), "the pool holds a few chunks, not the table");
    let pool = AdmissionPool::fixed(1, budget);
    let study = ExecutionContext::for_tests(1).with_admission(pool.clone());

    let refused = table.materialize(&plan, &study).unwrap_err();
    let FileSourceError::MemoryRefused { stage, required_bytes, available_bytes, .. } = &refused
    else {
        panic!("the resident route is refused before reading: {refused}")
    };
    assert_eq!(*stage, MemoryStage::Materialization);
    assert_eq!(*required_bytes, quote.total_bytes());
    assert_eq!(*available_bytes, budget);
    assert!(refused.next_attempt().unwrap().contains("summary route"));
    assert_eq!(pool.available().bytes(), budget);

    let summary =
        summarize_weighted_gaussian(&table, &spec(), CapacityControl::Glm, &options, &study)
            .unwrap();
    assert_eq!(pool.available().bytes(), budget, "every chunk lease was returned");
    assert_eq!(summary.rows_read, ROWS as u64);
    assert_eq!(summary.rows_used, ROWS as u64);
    assert_eq!(summary.design_columns, vec!["(intercept)", "x1", "x2"]);
    assert_eq!(summary.file_identity.rows().get(), ROWS as u64);
    // The run reports the projection and scan it executed as physical operators: the
    // closure's columns, the 256-row chunk quote, and the Gram of the three-column design.
    let effects: Vec<_> = summary.scan.iter().map(|operator| operator.effect()).collect();
    assert_eq!(
        effects,
        [antecedent_core::PhysicalEffect::Select, antecedent_core::PhysicalEffect::Scan]
    );
    let scan = &summary.scan[1];
    assert!(scan.estimates().scratch().unwrap() > 0);
    assert_eq!(scan.estimates().retained(), Some((9 + 6 + 2) * 8));
    assert!(scan.cancellation_points().contains(antecedent_core::CancellationPoint::Scan));
    let streamed = summary.output.into_resident().unwrap();

    let (design, response, weights) = resident_design(None);
    let mut resident = ResidentWeightedRows::try_new(&design, &response, &weights).unwrap();
    let reference = run_weighted_capacity(CapacityControl::Glm, &mut resident, &options)
        .unwrap()
        .into_resident()
        .unwrap();
    assert_eq!(streamed.coefficients, reference.coefficients, "the same rows, the same summary");
    assert_eq!(streamed.content_identity, reference.content_identity);
    assert_eq!(streamed.cross_products, reference.cross_products);
    // Independent weighted normal equations over the same generated rows.
    let independent = weighted_ols_reference(None);
    for (got, want) in streamed.coefficients.iter().zip(&independent) {
        assert!((got - want).abs() < 1e-8, "{:?} vs {independent:?}", streamed.coefficients);
    }
    assert!((streamed.coefficients[1] - 2.0).abs() < 0.05);
}
