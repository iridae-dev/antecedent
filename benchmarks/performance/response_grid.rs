// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_stats::StatsError;
mod response;
mod weight_validation;
use response::*;
use std::hint::black_box;
use std::io::{BufWriter, Write};

fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    let mut out = BufWriter::new(std::io::stdout().lock());
    let mut emit = |v: f64| out.write_all(&v.to_bits().to_le_bytes()).unwrap();
    for (name, n, scale, shift) in
        [("curve", 4000, 1.0, 0.), ("offset", 4000, 1e3, 1e12), ("large", 40000, 1.0, 0.)]
    {
        if !name.contains(&filter) {
            continue;
        }
        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut w = Vec::new();
        for i in 0..n {
            let z = -1. + 2. * i as f64 / (n - 1) as f64;
            let a = 0.7 * z + ((i * 37 % 101) as f64 / 100. - 0.5) * 0.3;
            x.push(a * scale);
            y.push(1. + 2. * a + 0.8 * z + 0.05 * (i as f64).sin() + shift);
            w.push((i % 11) as f64 / 5.);
        }
        let grid = [-0.4, -0.2, 0., 0.2, 0.4].map(|v| v * scale);
        let h = 0.15 * scale;
        for weighted in [false, true] {
            let t = std::time::Instant::now();
            let fits = grid.map(|at| {
                gaussian_local_quadratic_bias_corrected_influence(
                    black_box(&x),
                    &y,
                    at,
                    h,
                    weighted.then_some(w.as_slice()),
                )
                .unwrap()
            });
            eprintln!("{name}-bias-{weighted},{}", t.elapsed().as_micros());
            for (p, rows) in fits {
                for v in [
                    p.value,
                    p.first_derivative,
                    p.second_derivative,
                    p.robust_standard_error,
                    p.robust_first_derivative_standard_error,
                    p.robust_second_derivative_standard_error,
                ] {
                    emit(v)
                }
                for v in p.coefficient_covariance.into_iter().chain(rows).flatten() {
                    emit(v)
                }
            }
        }
        let mut ws = LocalQuadraticWorkspace::default();
        let t = std::time::Instant::now();
        let fits = grid.map(|at| {
            gaussian_local_quadratic_adjusted_influence_prechecked(
                &mut ws,
                black_box(&x),
                &y,
                at,
                h,
            )
            .unwrap()
        });
        eprintln!("{name}-adjusted,{}", t.elapsed().as_micros());
        for r in fits {
            let p = r.point;
            for v in [
                p.value,
                p.first_derivative,
                p.second_derivative,
                p.standard_error,
                p.first_derivative_standard_error,
                p.second_derivative_standard_error,
                p.local_ess,
                p.weight_sum,
                r.variance_degrees_of_freedom.unwrap(),
                r.robust_standard_error,
                r.robust_first_derivative_standard_error,
                r.robust_second_derivative_standard_error,
            ] {
                emit(v)
            }
            for v in r
                .coefficient_covariance
                .into_iter()
                .flatten()
                .chain(r.influences)
                .chain(r.first_derivative_influences)
            {
                emit(v)
            }
        }
    }
}
