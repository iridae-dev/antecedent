// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_kernels::{posterior_reduce, view};
mod gram;
mod numeric;
mod parcorr;
use parcorr::*;
use std::hint::black_box;

fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    for (name, n, batch) in [
        ("repeat", 4096, 64),
        ("distinct", 2000, 96),
        ("frame", 2000, 96),
        ("single", 4096, 1),
        ("retained", 4096, 1),
        ("odd", 509, 23),
        ("extreme", 257, 24),
    ] {
        if !name.contains(&filter) {
            continue;
        }
        let mut rng = antecedent_core::CausalRng::from_seed(24);
        let signal: Vec<_> = (0..n).map(|_| rng.next_f64() - 0.5).collect();
        let mut data = vec![signal.clone()];
        for j in 1..if name == "repeat" { 17 } else { 48 } {
            data.push(
                signal
                    .iter()
                    .map(|&v| {
                        let x = if j < 5 {
                            0.5 * v + rng.next_f64() - 0.5
                        } else {
                            rng.next_f64() - 0.5
                        };
                        if name == "extreme" {
                            match j % 7 {
                                0 => x * 1e200,
                                1 => x * 1e-150,
                                2 => 1e14 + x,
                                3 => 2.,
                                4 => x * 1e307,
                                _ => x,
                            }
                        } else {
                            x
                        }
                    })
                    .collect(),
            );
        }
        let columns: Vec<_> = data.iter().map(Vec::as_slice).collect();
        let frame = FrameParCorr::new(columns.clone()).unwrap();
        for width in [0, 1, 3, 6, 12] {
            let mut z = Vec::new();
            let queries: Vec<_> = (0..batch)
                .map(|i| {
                    let z_start = z.len();
                    let repeat = name == "repeat";
                    z.extend(
                        (0..width)
                            .map(|j| if repeat { 5 + (i + j) % 12 } else { 24 + (i * 7 + j) % 24 }),
                    );
                    ParCorrQuery {
                        x: if repeat { 0 } else { i / 12 },
                        y: if repeat { 1 + i % 4 } else { 12 + i % 12 },
                        z_start,
                        z_len: width,
                    }
                })
                .collect();
            let mut ws = ParCorrWorkspace::default();
            let mut out = vec![None; batch];
            for mode in [ParCorrMode::Native, ParCorrMode::Portable] {
                let mut work = |out: &mut [Option<f64>]| {
                    if matches!(name, "frame" | "retained") {
                        frame.batch(black_box(&queries), &z, out, &mut ws, mode)
                    } else {
                        partial_correlation_batch(
                            &columns,
                            black_box(&queries),
                            &z,
                            out,
                            &mut ws,
                            mode,
                        )
                    }
                    .unwrap()
                };
                work(&mut out);
                println!("{:?}", out.iter().map(|v| v.map(f64::to_bits)).collect::<Vec<_>>());
                let t = std::time::Instant::now();
                for _ in 0..if batch == 1 { 32 } else { 2 } {
                    work(black_box(&mut out));
                }
                if mode == ParCorrMode::Portable {
                    eprintln!("{name}-z{width},{}", t.elapsed().as_micros());
                }
                println!("{:?}", out.iter().map(|v| v.map(f64::to_bits)).collect::<Vec<_>>());
            }
        }
    }
}
