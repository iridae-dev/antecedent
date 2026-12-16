// SPDX-License-Identifier: MIT OR Apache-2.0
mod gradient_hmc;
mod metropolis;
mod sampler_admission;
use antecedent_core::ExecutionContext;
use gradient_hmc::*;
fn main() {
    let filter = std::env::args().nth(1).unwrap_or_default();
    for (family, n) in [("gaussian", 32), ("poisson", 8), ("logistic", 8)] {
        let target = |x: &[f64]| {
            let mut lp = 0.;
            let g = x
                .iter()
                .map(|&v| {
                    lp -= 0.5 * v * v;
                    match family {
                        "poisson" => {
                            let rate = v.exp();
                            lp += 2. * v - rate;
                            2. - rate - v
                        }
                        "logistic" => {
                            let z = (-v.abs()).exp();
                            lp += v - 2. * (v.max(0.) + z.ln_1p());
                            1. - 2. / (1. + (-v).exp()) - v
                        }
                        _ => -v,
                    }
                })
                .collect();
            Some((lp, g))
        };
        for method in ["hmc", "nuts", "tempered"] {
            let name = format!("{family}-{method}");
            if !name.contains(&filter) {
                continue;
            }
            let ctx = ExecutionContext::production(31, 1);
            let center = vec![0.; n];
            let opts = NutsOptions {
                chains: 2,
                warmup: 160,
                draws: 256,
                max_depth: 7,
                initial_step: 0.2,
                target_accept: 0.8,
            };
            let fixed = GradientHmcOptions {
                chains: 2,
                warmup: 160,
                draws: 256,
                leapfrog_steps: 12,
                ..Default::default()
            };
            let t = std::time::Instant::now();
            let result = match method {
                "hmc" => sample_gradient_hmc_dispersed_parallel(&center, 0.2, fixed, &ctx, &target),
                "nuts" => sample_nuts_dispersed_parallel(&center, 0.2, opts, &ctx, &target),
                _ => sample_tempered_nuts_dispersed_parallel(
                    &center,
                    0.2,
                    opts,
                    &[1., 0.5, 0.25],
                    &ctx,
                    &target,
                ),
            }
            .unwrap();
            eprintln!("{name},{}", t.elapsed().as_micros());
            println!("{name} {:?}", result.accepted);
            assert_eq!(result.samples.len(), 512 * n);
            for x in result.samples {
                assert!(x.is_finite());
                std::io::Write::write_all(&mut std::io::stdout(), &x.to_bits().to_le_bytes())
                    .unwrap();
            }
        }
    }
}
