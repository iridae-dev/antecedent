// SPDX-License-Identifier: MIT OR Apache-2.0
//! Single-threaded throughput controls for macOS. No fast math or fused operations.
use antecedent_core::{CanonicalWriter, blake3_hex};
use antecedent_kernels::{cholesky::chol_inverse, scalar::pairwise_l1_fill};
use std::hint::black_box;

#[cfg(target_os = "macos")]
fn cpu_us() -> u64 {
    unsafe extern "C" {
        fn clock() -> std::ffi::c_ulong;
    }
    // SAFETY: Darwin clock has no preconditions and returns process microseconds.
    unsafe { clock() }
}
#[cfg(not(target_os = "macos"))]
fn cpu_us() -> u64 {
    panic!("process CPU timer requires macOS")
}

fn measure(label: &str, n: usize, units: usize, mut run: impl FnMut()) {
    run();
    let mut samples = Vec::new();
    for _ in 0..9 {
        let start = cpu_us();
        let mut count = 0;
        loop {
            run();
            count += 1;
            let elapsed = cpu_us() - start;
            if elapsed >= 20000 {
                samples.push(elapsed as f64 * 1000. / count as f64);
                break;
            }
        }
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "{label},{n},{units},{:.2},{:.3},{:.2},{:.2}",
        samples[4],
        units as f64 / samples[4],
        samples[0],
        samples[8]
    );
}

fn main() {
    println!("operation,width,units,median_ns,giga_units_sec,min_ns,max_ns");
    // Compare canonical streaming with one BLAKE3 call on the same
    // preframed bytes. Materialization of the reference is outside timing.
    for n in [8usize, 32, 64] {
        let values: Vec<_> = (0..20003 * n).map(|i| (i as f64).sin()).collect();
        let tag = "design";
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(tag.len() as u64).to_le_bytes());
        bytes.extend_from_slice(tag.as_bytes());
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for v in &values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let stream = || CanonicalWriter::new(tag).reals(black_box(&values)).finish_hex();
        let raw = || blake3_hex(black_box(&bytes));
        assert_eq!(stream(), raw());
        measure("preframed_bytes", n, bytes.len(), || {
            black_box(raw());
        });
        measure("canonical_bytes", n, bytes.len(), || {
            black_box(stream());
        });
    }
    for n in [256usize, 512, 1024, 2048] {
        let x: Vec<_> = (0..n).map(|i| (i as f64).sin()).collect();
        let mut out = vec![0.; n * n];
        measure("store_bytes", n, n * n * 8, || {
            black_box(&mut out).fill(black_box(1.25));
            black_box(&out);
        });
        measure("pair_bytes", n, n * n * 8, || {
            pairwise_l1_fill(black_box(&x), &mut out).unwrap();
            black_box(&out);
        });
    }
    // A register-resident arithmetic reference. Each broadcast scales
    // sixteen fixed values, keeping sixteen independent ordered sums.
    let factors: Vec<_> = (0..4096).map(|i| (f64::from(i) * 0.1).sin()).collect();
    let src: [f64; 16] = std::array::from_fn(|i| factors[i + 1]);
    measure("register_updates", 16, factors.len() * 16, || {
        let mut acc = [0.0; 16];
        let b = black_box(src);
        for &a in black_box(&factors) {
            for j in 0..16 {
                acc[j] -= a * b[j];
            }
        }
        black_box(acc);
    });
    for n in [32usize, 64, 128, 256] {
        let mut l: Vec<_> = (0..n * n).map(|i| (i as f64).sin() * 0.02).collect();
        for i in 0..n {
            l[i * n + i] = 1.25;
        }
        // Dense-equivalent work for comparisons across revisions. Later builds
        // skip known zeros, so this is not an executed instruction count.
        measure("inverse_updates", n, n * n * (n - 1), || {
            black_box(chol_inverse(black_box(&l), n));
        });
    }
}
