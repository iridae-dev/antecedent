//! Batched posterior functional evaluation benchmark .
#![allow(
    missing_docs,
    reason = "benchmark crate root: the criterion macros generate undocumented public items"
)]
#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use std::sync::Arc;

use antecedent_core::ExecutionContext;
use antecedent_estimate::{CompiledGCompAte, GCompAteEvaluator, PosteriorFunctionalEvaluator};
use antecedent_prob::{EffectBatch, PosteriorDraws, PosteriorEvalWorkspace, PosteriorSchema};
use antecedent_stats::GlmFamily;
use criterion::{Criterion, black_box, criterion_group, criterion_main};

fn bench_gcomp_eval(c: &mut Criterion) {
    let nrows = 400usize;
    let ncols = 3usize;
    let n_draws = 512usize;
    let mut matrix = vec![0.0; nrows * ncols];
    for r in 0..nrows {
        matrix[r] = 1.0;
        matrix[nrows + r] = (r % 2) as f64;
        matrix[2 * nrows + r] = (r as f64) * 0.01;
    }
    let mut coef_vals = vec![0.0; n_draws * ncols];
    for d in 0..n_draws {
        coef_vals[d] = 0.1;
        coef_vals[n_draws + d] = 2.0;
        coef_vals[2 * n_draws + d] = 0.3;
    }
    let draws =
        PosteriorDraws::from_column_major(PosteriorSchema::coefficients(ncols), n_draws, coef_vals)
            .unwrap();
    let evaluator = GCompAteEvaluator {
        family: GlmFamily::GaussianIdentity,
        treatment_col: 1,
        active: 1.0,
        control: 0.0,
        nrows,
        ncols,
        matrix: Arc::from(matrix),
    };
    let compiled = evaluator.compile().unwrap();
    let mut ws = PosteriorEvalWorkspace::default();
    ws.prepare(n_draws, ncols);
    let grow0 = ws.grow_count;
    let mut out = EffectBatch::default();
    out.prepare(n_draws);
    let batch = draws.batch(0, n_draws).unwrap();
    let ctx = ExecutionContext::for_tests(1);

    evaluator.evaluate_batch(&compiled, batch, &mut out, &mut ws, &ctx).unwrap();
    assert!(out.values[..n_draws].iter().all(|value| value.to_bits() == 2.0_f64.to_bits()));

    c.bench_function("posterior_gcomp_eval_n400_d512", |b| {
        b.iter(|| {
            evaluator
                .evaluate_batch(black_box(&compiled), black_box(batch), &mut out, &mut ws, &ctx)
                .unwrap();
            black_box(out.values[0]);
        });
    });
    assert_eq!(ws.grow_count, grow0, "eval workspace must reuse buffers");
    let _ = CompiledGCompAte;
}

fn check_serial_draw_tiles() {
    // The three rows share the same mean for a treatment-only design;
    // seven draws also exercise a partial final tile.
    let coefficients = [-1.0, -0.4, -0.0, 0.1, 0.3, 0.4, 1.0];
    let family = GlmFamily::BinomialLogit;
    let active = 1.0;
    let control = -0.5;
    let evaluator = GCompAteEvaluator {
        family,
        treatment_col: 0,
        active,
        control,
        nrows: 3,
        ncols: 1,
        matrix: Arc::from([0.0; 3]),
    };
    let draws = PosteriorDraws::from_column_major(
        PosteriorSchema::coefficients(1),
        coefficients.len(),
        coefficients.to_vec(),
    )
    .unwrap();
    let mut out = EffectBatch::default();
    let ctx = ExecutionContext::for_tests(1);
    evaluator
        .evaluate_batch(
            &evaluator.compile().unwrap(),
            draws.batch(0, draws.n_draws).unwrap(),
            &mut out,
            &mut PosteriorEvalWorkspace::default(),
            &ctx,
        )
        .unwrap();
    for (&beta, &observed) in coefficients.iter().zip(&out.values) {
        let difference = family.mean_from_eta(beta * active) - family.mean_from_eta(beta * control);
        let expected = [difference; 3].into_iter().sum::<f64>() / 3.0;
        assert_eq!(observed.to_bits(), expected.to_bits());
    }
}

fn bench_nonlinear_gcomp(c: &mut Criterion) {
    check_serial_draw_tiles();
    let ncols = 32;
    let n_draws = 128;
    let ctx = ExecutionContext::for_tests(1);
    let mut group = c.benchmark_group("posterior_gcomp_nonlinear");
    for nrows in [400, 20_003, 100_003] {
        let matrix = (0..ncols)
            .flat_map(|column| {
                (0..nrows).map(move |row| {
                    if column == 0 {
                        1.0
                    } else {
                        ((row * (column + 3) % 103) as f64 - 51.0) / 51.0
                    }
                })
            })
            .collect::<Arc<[f64]>>();
        let coefficient_values: Vec<f64> =
            (0..ncols * n_draws).map(|index| ((index % 97) as f64 - 48.0) / 480.0).collect();
        let draws = PosteriorDraws::from_column_major(
            PosteriorSchema::coefficients(ncols),
            n_draws,
            coefficient_values,
        )
        .unwrap();
        let evaluator = GCompAteEvaluator {
            family: GlmFamily::BinomialLogit,
            treatment_col: 1,
            active: 1.0,
            control: 0.0,
            nrows,
            ncols,
            matrix,
        };
        let compiled = evaluator.compile().unwrap();
        let mut ws = PosteriorEvalWorkspace::default();
        let mut out = EffectBatch::default();
        let batch = draws.batch(0, n_draws).unwrap();
        let mut run = || {
            evaluator
                .evaluate_batch(black_box(&compiled), black_box(batch), &mut out, &mut ws, &ctx)
                .unwrap();
        };
        group.bench_function(format!("n{nrows}_p{ncols}_d{n_draws}"), |b| b.iter(&mut run));
        run();
        println!(
            "GCOMP_BITS n{nrows} {:?}",
            out.values[..n_draws].iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
        );
    }
    group.finish();
}

criterion_group!(benches, bench_gcomp_eval, bench_nonlinear_gcomp);
criterion_main!(benches);
