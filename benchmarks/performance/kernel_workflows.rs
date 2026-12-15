// SPDX-License-Identifier: MIT OR Apache-2.0
//! Full fits using the weighted design from antecedent-prob/benches/laplace_glm.rs.
use antecedent_prob::{
    BayesDesignRef, BayesFitOptions, BayesLikelihood, GaussianCoefficientPrior, LaplaceWorkspace,
    PriorSet, PriorSpec, fit_laplace_glm,
};
use std::{hint::black_box, time::Instant};

#[cfg(target_os = "macos")]
fn clock_us() -> u64 {
    unsafe extern "C" {
        fn clock() -> std::ffi::c_ulong;
    }
    // SAFETY: Darwin clock takes no arguments and returns process microseconds.
    unsafe { clock() }
}
#[cfg(not(target_os = "macos"))]
fn clock_us() -> u64 {
    0
}

fn main() {
    let reps = std::env::args().nth(1).unwrap().parse::<usize>().unwrap();
    for (kind, likelihood) in [
        ("logit", BayesLikelihood::BernoulliLogit),
        ("gaussian", BayesLikelihood::GaussianIdentity),
    ] {
        for (nrows, ncols) in [(20003, 8), (20003, 32), (20003, 64), (1025, 97)] {
            let mut state = 17_u64;
            let mut uniform = || {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                ((state >> 40) as f64) / (1_u64 << 24) as f64
            };
            let mut x = vec![1.0; nrows * ncols];
            for value in &mut x[nrows..] {
                *value = 2.0 * uniform() - 1.0;
            }
            let y: Vec<f64> = x[nrows..2 * nrows]
                .iter()
                .map(
                    |&value| {
                        if uniform() < 1.0 / (1.0 + (-0.25 - value).exp()) { 1.0 } else { 0.0 }
                    },
                )
                .collect();
            let y = if kind == "gaussian" {
                x[nrows..2 * nrows].iter().map(|&v| 0.2 + v + uniform() - 0.5).collect()
            } else {
                y
            };
            let weights: Vec<f64> =
                (0..nrows).map(|row| if row % 23 == 0 { 0.0 } else { 0.75 + uniform() }).collect();
            let design = BayesDesignRef {
                x_colmajor: &x,
                nrows,
                ncols,
                y: &y,
                weights: Some(&weights),
                offsets: None,
            };
            let prior = PriorSet {
                specs: vec![PriorSpec::GaussianCoefficients(GaussianCoefficientPrior::isotropic(
                    ncols, 10.0,
                ))],
                contrast: None,
                categorical: Vec::new(),
                restrictions: Vec::new(),
            };
            let opts = BayesFitOptions { n_draws: 64, seed: 1, max_iter: 40, grad_tol: 1e-8 };
            let mut ws = LaplaceWorkspace::default();
            for fresh in [true, false] {
                let mut run = || {
                    if fresh {
                        ws = LaplaceWorkspace::default();
                    }
                    fit_laplace_glm(likelihood, black_box(design), &prior, &opts, &mut ws).unwrap()
                };

                let record = |fit: &antecedent_prob::BayesFitResult| {
                    assert_eq!(fit.draws.n_draws, opts.n_draws);
                    assert!(fit.diagnostics.converged);
                    let bits = |values: &[f64]| {
                        values.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
                    };
                    format!(
                        "LAPLACE_BITS {kind} {fresh} p{ncols} {:?}",
                        (
                            &fit.diagnostics,
                            fit.diagnostics.grad_inf_norm.to_bits(),
                            fit.diagnostics.hessian_condition.to_bits(),
                            &fit.draws.schema,
                            fit.draws.n_draws,
                            bits(&fit.map),
                            fit.cov.as_deref().map(bits),
                            bits(&fit.draws.values),
                        )
                    )
                };
                let reference = record(&run());
                let mut samples = Vec::new();
                for _ in 0..reps {
                    let begin = Instant::now();
                    let start = clock_us();
                    let result = black_box(run());
                    let cpu = clock_us() - start;
                    let wall = begin.elapsed().as_micros();
                    samples.push((cpu, wall));
                    assert_eq!(record(&result), reference);
                }
                eprintln!("{kind},{fresh},{nrows},{ncols},{samples:?}");
                println!("{reference}");
            }
        }
    }
}
