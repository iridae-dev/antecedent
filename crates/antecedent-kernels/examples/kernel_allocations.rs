//! Allocation measurements for kernel calls with fixture setup outside the window.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::KernelPolicy;
use antecedent_core::measurement_record::ResourceProbe;
use antecedent_kernels::native_probe::{CountingAllocator, NativeProbe, allocation_sample};
use antecedent_kernels::{
    F64VectorView, ParCorrMode, ParCorrQuery, ParCorrWorkspace, gather, partial_correlation_batch,
    portable,
};
use std::hint::black_box;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator::new();

fn observe(name: &str, repeat: usize, run: impl FnOnce()) {
    let before = allocation_sample().expect("fixture installed the allocator");
    NativeProbe.begin_window();
    run();
    let after = allocation_sample().expect("allocator still installed");
    println!(
        "{name} {repeat} {} {} {} {}",
        after.count - before.count,
        after.total_bytes - before.total_bytes,
        after.peak_live_bytes.saturating_sub(before.live_bytes),
        after.live_bytes.saturating_sub(before.live_bytes),
    );
}

fn main() {
    let data: Vec<f64> = (0..131_072).map(f64::from).collect();
    let indices: Vec<_> = (0..data.len()).step_by(10).collect();
    let mut out = vec![0.0; indices.len()];
    let source = F64VectorView::contiguous(&data);
    let policy = KernelPolicy::default_policy();
    let weights = vec![0.5; 10_000];

    let columns: Vec<Vec<_>> = (0..8)
        .map(|column| {
            (0..10_003)
                .map(|row| {
                    (f64::from(row) * (0.03 + f64::from(column) * 0.02)).sin()
                        + f64::from(((row + 13) * (column + 37)) % 113) / 227.0
                })
                .collect()
        })
        .collect();
    let columns: Vec<_> = columns.iter().map(Vec::as_slice).collect();
    let queries = [ParCorrQuery { x: 0, y: 1, z_start: 0, z_len: 3 }; 64];
    let mut scores = [None; 64];
    let mut evaluate = |workspace: &mut ParCorrWorkspace| {
        partial_correlation_batch(
            black_box(&columns),
            &queries,
            &[2, 3, 4],
            black_box(&mut scores),
            workspace,
            ParCorrMode::Portable,
        )
        .unwrap();
        assert!(scores.iter().all(Option::is_some));
    };
    let mut warm = ParCorrWorkspace::default();
    evaluate(&mut warm);

    for repeat in 0..7 {
        observe("gather_1mib", repeat, || {
            gather(&policy, source, &indices, black_box(&mut out)).unwrap();
        });
        assert_eq!(out[1].to_bits(), 10.0_f64.to_bits());
        observe("weighted_sum_n10k", repeat, || {
            black_box(portable::weighted_sum(&data[..weights.len()], &weights).unwrap());
        });
        let mut cold = ParCorrWorkspace::default();
        observe("parcorr_q64_z3_empty_workspace", repeat, || evaluate(&mut cold));
        observe("parcorr_q64_z3_reused_workspace", repeat, || evaluate(&mut warm));
    }
}
