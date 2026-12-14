//! Laplace GLM workspace-reuse benchmark .
#![allow(
    missing_docs,
    reason = "benchmark crate root: the criterion macros generate undocumented public items"
)]

use antecedent_prob::{
    BayesDesignRef, BayesFitOptions, BayesLikelihood, GaussianCoefficientPrior, LaplaceWorkspace,
    PriorSet, PriorSpec, fit_laplace_glm,
};
use criterion::{Criterion, black_box, criterion_group, criterion_main};

fn make_design(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0; n * 3];
    let mut y = vec![0.0; n];
    for r in 0..n {
        let z = (r as f64) * 0.01;
        x[r] = 1.0;
        x[n + r] = z;
        x[2 * n + r] = z * z;
        y[r] = 0.2 + 0.5 * z - 0.1 * z * z;
    }
    (x, y)
}

/// Rows from `ANTECEDENT_LANE_ROWS` (the performance lanes' row tier), else the registered 500.
fn lane_rows() -> usize {
    std::env::var("ANTECEDENT_LANE_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(500)
}

fn bench_laplace(c: &mut Criterion) {
    let n = lane_rows();
    let (x, y) = make_design(n);
    let prior = PriorSet {
        specs: vec![PriorSpec::GaussianCoefficients(GaussianCoefficientPrior::isotropic(3, 10.0))],
        contrast: None,
        categorical: Vec::new(),
        restrictions: Vec::new(),
    };
    let design =
        BayesDesignRef { x_colmajor: &x, nrows: n, ncols: 3, y: &y, weights: None, offsets: None };
    let opts = BayesFitOptions { n_draws: 256, seed: 1, max_iter: 40, grad_tol: 1e-8 };

    let mut ws = LaplaceWorkspace::default();
    // Warm-up for joint (β, λ) state under the default InvGamma residual model (dim = p+1).
    ws.prepare(n, 4, opts.n_draws);
    let grow_before = ws.grow_count;

    c.bench_function("laplace_gaussian_n500_p3", |b| {
        b.iter(|| {
            let fit = fit_laplace_glm(
                BayesLikelihood::GaussianIdentity,
                black_box(design),
                black_box(&prior),
                black_box(&opts),
                &mut ws,
            )
            .unwrap();
            black_box(fit.map[0]);
        });
    });

    assert_eq!(ws.grow_count, grow_before, "Laplace workspace must not grow across repeated fits");
}

fn bench_laplace_wide_logit(c: &mut Criterion) {
    let nrows = 20_003;
    let mut group = c.benchmark_group("laplace_logit");
    for ncols in [8, 32, 64] {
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
            .map(|&value| if uniform() < 1.0 / (1.0 + (-0.25 - value).exp()) { 1.0 } else { 0.0 })
            .collect();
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
        let mut run = || {
            fit_laplace_glm(
                BayesLikelihood::BernoulliLogit,
                black_box(design),
                &prior,
                &opts,
                &mut ws,
            )
            .unwrap()
        };
        group.bench_function(format!("n{nrows}_p{ncols}"), |b| b.iter(&mut run));
        let fit = run();
        assert_eq!(fit.draws.n_draws, opts.n_draws);
        assert!(fit.diagnostics.converged);
        let bits = |values: &[f64]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        println!(
            "LAPLACE_BITS p{ncols} {:?}",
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
        );
    }
    group.finish();
}

criterion_group!(benches, bench_laplace, bench_laplace_wide_logit);
criterion_main!(benches);
