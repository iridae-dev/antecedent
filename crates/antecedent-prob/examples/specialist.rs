// SPDX-License-Identifier: MIT OR Apache-2.0
//! Numerical companion for benchmarks/comparative/specialist.py.
use antecedent_core::ExecutionContext;
use antecedent_prob::gradient_hmc::{
    GradientHmcOptions, NutsOptions, sample_gradient_hmc_dispersed_parallel,
    sample_nuts_with_diagnostics,
};
use antecedent_stats::FaerBackend;
use std::{
    io::{self, Read, Write},
    time::Instant,
};

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut out = io::BufWriter::new(io::stdout().lock());
    if args[0] == "qr" {
        let n: usize = args[1].parse().unwrap();
        let p: usize = args[2].parse().unwrap();
        let mut data = vec![0u8; 8 * n * (p + 1)];
        io::stdin().read_exact(&mut data).unwrap();
        let values: Vec<_> =
            data.chunks_exact(8).map(|v| f64::from_le_bytes(v.try_into().unwrap())).collect();
        let (x, y) = values.split_at(n * p);
        let start = Instant::now();
        let beta = if args[3] == "singular" {
            FaerBackend.min_norm_least_squares(x, n, p, y).unwrap().coefficients
        } else {
            FaerBackend.least_squares_coefficients(x, n, p, y).unwrap()
        };
        writeln!(out, "{}", start.elapsed().as_nanos()).unwrap();
        for b in beta {
            out.write_all(&b.to_le_bytes()).unwrap();
        }
        return;
    }
    let ctx = ExecutionContext::production(args[1].parse().unwrap(), 1);
    // Independent standard normal priors, binomial observations (7/10, 4/10)
    // on the linear predictors a+b and a-b.
    let target = |x: &[f64]| {
        let (a, b) = (x[0], x[1]);
        let mut logp = -0.5 * (a * a + b * b);
        let (mut da, mut db) = (-a, -b);
        for (s, k) in [(1., 7.), (-1., 4.)] {
            let z = a + s * b;
            logp += k * z - 10. * (z.max(0.) + (-z.abs()).exp().ln_1p());
            let g = k - 10. / (1. + (-z).exp());
            da += g;
            db += s * g;
        }
        Some((logp, vec![da, db]))
    };
    let start = Instant::now();
    let draws = if args[0] == "nuts" {
        let (draws, diag) = sample_nuts_with_diagnostics(
            &[0., 0.],
            1.,
            NutsOptions {
                chains: 4,
                warmup: 500,
                draws: 1000,
                max_depth: 8,
                initial_step: 0.2,
                target_accept: 0.8,
            },
            &ctx,
            &target,
        )
        .unwrap();
        let ns = start.elapsed().as_nanos();
        writeln!(
            out,
            "{ns} {} {}",
            diag.chains.iter().map(|c| c.sampling.divergences).sum::<usize>(),
            diag.chains.iter().map(|c| c.sampling.max_depth_hits).sum::<usize>()
        )
        .unwrap();
        draws
    } else {
        assert_eq!(args[0], "hmc");
        let draws = sample_gradient_hmc_dispersed_parallel(
            &[0., 0.],
            1.,
            GradientHmcOptions {
                chains: 4,
                warmup: 500,
                draws: 1000,
                leapfrog_steps: 5,
                initial_step: 0.2,
                target_accept: 0.8,
            },
            &ctx,
            &target,
        )
        .unwrap();
        writeln!(out, "{}", start.elapsed().as_nanos()).unwrap();
        draws
    };
    for v in draws.samples {
        out.write_all(&v.to_le_bytes()).unwrap();
    }
}
