// SPDX-License-Identifier: MIT OR Apache-2.0
pub(crate) fn probe() {
    use std::hint::black_box as bb;
    let filter = std::env::args().nth(1).unwrap_or_default();
    let run = |x: &[f64], n, p, y: &[f64]| {
        let r = FaerBackend
            .least_squares_coefficients_and_rss(x, n, p, y)
            .map(|(b, rss)| (b.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), rss.to_bits()));
        println!("{r:?}");
    };
    for (n, p, reps) in [
        (128, 2, 2048),
        (1024, 2, 512),
        (4096, 2, 128),
        (1024, 5, 256),
        (4097, 9, 48),
        (2048, 24, 16),
    ] {
        let weight: Vec<_> = (0..n).map(|i| [0_f64, 1., 1., 2., 0., 3.][i % 6].sqrt()).collect();
        let mut x = weight.clone();
        for j in 1..p {
            x.extend(
                (0..n).map(|i| weight[i] * ((i + j * 13) as f64 * (1.71 + j as f64 * 0.19)).sin()),
            );
        }
        let y: Vec<_> = (0..n)
            .map(|i| 0.125 * weight[i] + x[i + n] * 1.3 + (i as f64 * 3.1).cos() * 0.02 * weight[i])
            .collect();
        let (b, rss) = FaerBackend.least_squares_coefficients_and_rss(&x, n, p, &y).unwrap();
        let mut ws = LeastSquaresWorkspace::default();
        let full = FaerBackend.least_squares(&x, n, p, &y, &mut ws).unwrap();
        assert!(full.coefficients.iter().zip(&b).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(full.rss.to_bits(), rss.to_bits());
        run(&x, n, p, &y);
        macro_rules! bench {
            ($kind:expr,$body:expr) => {{
                let label = format!("{}-{n}x{p}", $kind);
                if label.contains(&filter) {
                    let start = std::time::Instant::now();
                    for _ in 0..reps {
                        let _ = bb($body);
                    }
                    eprintln!("{label},{}", start.elapsed().as_micros());
                }
            }};
        }
        bench!(
            "solve",
            FaerBackend.least_squares_coefficients_and_rss(bb(&x), n, p, bb(&y)).unwrap()
        );
        bench!("coefficients", solve_full_rank(bb(&x), n, p, bb(&y)).unwrap());
        let mut scales = vec![];
        bench!("scales", write_column_scales(bb(&x), n, p, bb(&mut scales)));
        write_column_scales(&x, n, p, &mut scales);
        let scope = serial_scope();
        let mut scratch = FactorScratch::new();
        bench!("qr", factor_equilibrated(bb(&x), n, p, &scales, scope, &mut scratch).unwrap());
        let qr = factor_equilibrated(&x, n, p, &scales, scope, &mut scratch).unwrap();
        bench!("rhs", solve_equilibrated(&qr, &x, bb(&y), &scales, scope, &mut scratch).unwrap());
        bench!("rss", probe_rss(bb(&x), n, p, bb(&y), bb(&b)));
    }
    for n in 1..=35 {
        for p in 1..=10 {
            let mut x: Vec<_> =
                (0..n * p).map(|i| ((i * i + 17 * i + 7) as f64 * 0.173).cos()).collect();
            let y: Vec<_> = (0..n).map(|i| x[i] + if i % 3 == 0 { 1e-14 } else { 0. }).collect();
            run(&x, n, p, &y);
            for scale in [1e-200, 1e200] {
                run(&x, n, p, &y.iter().map(|a| a * scale).collect::<Vec<_>>());
            }
            if p > 1 {
                x.copy_within(..n, n);
                run(&x, n, p, &y);
            }
            x[0] = f64::NAN;
            run(&x, n, p, &y);
        }
    }
}
