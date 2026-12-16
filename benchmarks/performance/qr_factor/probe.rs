// SPDX-License-Identifier: MIT OR Apache-2.0
pub(crate) fn probe() {
    use std::hint::black_box as bb;
    let filter = std::env::args().nth(1).unwrap_or_default();
    let scope = serial_scope();
    let mut scratch = FactorScratch::new();
    let mut bytes = Vec::new();
    let check = |bytes: &mut Vec<u8>, x: &[f64], n: usize, p: usize| {
        let mut scales = vec![];
        write_column_scales(x, n, p, &mut scales);
        let qr = factor_equilibrated(x, n, p, &scales, scope, &mut FactorScratch::new()).unwrap();
        for m in [qr.matrix.as_ref(), qr.q_coeff.as_ref()] {
            for j in 0..m.ncols() {
                for i in 0..m.nrows() {
                    let v = m[(i, j)];
                    bytes.extend(v.to_le_bytes());
                }
            }
        }
        let y: Vec<_> = (0..n).map(|i| (i as f64 * 1.52).cos()).collect();
        let out = FaerBackend
            .least_squares_coefficients_and_rss(x, n, p, &y)
            .map(|(b, r)| (b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), r.to_bits()));
        let (rank, rc) = qr.rank_and_rcond(n);
        println!(
            "{n} {p} {:?} {:?} {rank} {:?} {out:?}",
            &qr.perm_forward[..],
            &qr.perm_inverse[..],
            rc.map(f64::to_bits)
        );
    };
    for (n, p, reps) in [
        (32, 1, 4096),
        (128, 1, 4096),
        (1024, 1, 512),
        (32, 2, 4096),
        (128, 2, 2048),
        (129, 2, 2048),
        (1024, 2, 512),
        (4096, 2, 128),
        (1024, 5, 256),
        (4097, 9, 48),
        (2048, 4, 128),
        (2048, 8, 64),
        (2048, 16, 32),
        (2048, 24, 16),
        (2048, 64, 4),
        (4096, 8, 32),
        (4096, 24, 8),
        (4096, 64, 4),
        (6144, 24, 8),
        (8192, 32, 4),
        (8192, 5, 32),
        (16384, 16, 4),
        (2049, 24, 16),
    ] {
        let x: Vec<_> = (0..n * p)
            .map(|k| {
                let i = k % n;
                let j = k / n;
                let w = [0_f64, 1., 1., 2., 0., 3.][i % 6].sqrt();
                if j == 0 { w } else { w * ((i + j * 13) as f64 * (1.71 + j as f64 * 0.19)).sin() }
            })
            .collect();
        let y: Vec<_> = (0..n).map(|i| (i as f64 * 1.52).cos()).collect();
        check(&mut bytes, &x, n, p);
        let mut scales = vec![];
        write_column_scales(&x, n, p, &mut scales);
        let gather = || Mat::<f64>::from_fn(n, p, |i, j| x[j * n + i] / scales[j]);
        if filter == "overhead" {
            let block = recommended_block_size::<f64>(n, p);
            let par = scope.parallelism();
            let req = qr_in_place_scratch::<usize, f64>(n, p, block, par, Spec::default());
            let mut work = MemBuffer::new(req);
            let mut q = Mat::<f64>::zeros(block, p);
            let mut forward = vec![0usize; p];
            let mut inverse = vec![0usize; p];
            let mut production = vec![];
            let mut bare = vec![];
            for pair in 0..13 {
                for direct in [pair % 2 == 0, pair % 2 != 0] {
                    let mut elapsed = std::time::Duration::ZERO;
                    let batch = reps.min(16);
                    for _ in 0..reps / batch {
                        let mut matrices: Vec<_> = (0..batch).map(|_| gather()).collect();
                        let start = std::time::Instant::now();
                        for matrix in &mut matrices {
                            if direct {
                                let _ = qr_in_place(
                                    bb(matrix.as_mut()),
                                    q.as_mut(),
                                    &mut forward,
                                    &mut inverse,
                                    par,
                                    MemStack::new(&mut work),
                                    Spec::default(),
                                );
                                bb((&q, &forward, &inverse));
                            } else {
                                bb(pivoted_qr_in_place(bb(matrix.as_mut()), scope, &mut scratch)
                                    .unwrap());
                            }
                        }
                        elapsed += start.elapsed();
                        bb(matrices);
                    }
                    if direct {
                        bare.push(elapsed.as_micros());
                    } else {
                        production.push(elapsed.as_micros());
                    }
                }
            }
            bare.sort_unstable();
            production.sort_unstable();
            eprintln!(
                "| {n} × {p} | {} | {} | {:.2}× |",
                bare[6],
                production[6],
                production[6] as f64 / bare[6] as f64
            );
            continue;
        }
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
        bench!("gather", bb(gather)());
        bench!("factor", factor_equilibrated(bb(&x), n, p, &scales, scope, &mut scratch).unwrap());
        bench!(
            "solve",
            FaerBackend.least_squares_coefficients_and_rss(bb(&x), n, p, bb(&y)).unwrap()
        );
        let unit: Vec<_> = x.iter().enumerate().map(|(i, &v)| v / scales[i / n]).collect();
        let ones = vec![1.0; p];
        check(&mut bytes, &unit, n, p);
        bench!(
            "unit-factor",
            factor_equilibrated(bb(&unit), n, p, bb(&ones), scope, &mut scratch).unwrap()
        );
        bench!(
            "unit-solve",
            FaerBackend.least_squares_coefficients_and_rss(bb(&unit), n, p, bb(&y)).unwrap()
        );
        let weights: Vec<f64> = (0..n).map(|i| [1.0, 0., 0.5, 1.25, 1.75][i % 5]).collect();
        let mut ws = LeastSquaresWorkspace::default();
        let (beta, rank, rc) = solve_row_scaled(&x, n, p, &weights, &y, &mut ws).unwrap();
        println!(
            "scaled {rank} {:?} {:?}",
            rc.map(f64::to_bits),
            beta.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        for v in &ws.scratch[..n * p] {
            bytes.extend(v.to_le_bytes());
        }
        bench!("weighted", solve_row_scaled(bb(&x), n, p, bb(&weights), &y, &mut ws).unwrap());
        let label = format!("pivot-{n}x{p}");
        if label.contains(&filter) {
            let mut elapsed = std::time::Duration::ZERO;
            let batch = reps.min(16);
            for _ in 0..reps / batch {
                let mut matrices: Vec<_> = (0..batch).map(|_| gather()).collect();
                let start = std::time::Instant::now();
                for matrix in &mut matrices {
                    bb(pivoted_qr_in_place(bb(matrix.as_mut()), scope, &mut scratch).unwrap());
                }
                elapsed += start.elapsed();
                bb(matrices);
            }
            eprintln!("{label},{}", elapsed.as_micros());
        }
    }
    if filter.is_empty() {
        for n in (1..=140).chain([255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 4097]) {
            for p in 1..=3 {
                for mode in 0..10 {
                    let x: Vec<_> = (0..n * p)
                        .map(|k| {
                            let i = k % n;
                            let j = k / n;
                            let u = (i as f64 * 0.991).sin();
                            let v = ((k * k + 7) as f64 * 0.173).cos();
                            match mode {
                                0 => v,
                                1 => 0.,
                                2 => u,
                                3 => u + v * 1e-12,
                                4 => {
                                    if j == 0 {
                                        v
                                    } else {
                                        1.
                                    }
                                }
                                5 => {
                                    if i == j {
                                        1.
                                    } else {
                                        -0.
                                    }
                                }
                                6 => {
                                    if j == 0 {
                                        0.
                                    } else {
                                        v
                                    }
                                }
                                7 => {
                                    if j == 1 {
                                        1e200 * v
                                    } else {
                                        1e-200 * u
                                    }
                                }
                                8 => {
                                    if i == 0 {
                                        1.
                                    } else {
                                        1e-290 * v
                                    }
                                }
                                _ => {
                                    if i % 3 == 0 {
                                        0.
                                    } else {
                                        v
                                    }
                                }
                            }
                        })
                        .collect();
                    check(&mut bytes, &x, n, p);
                }
            }
        }
    }
    std::io::Write::write_all(&mut std::io::stdout(), &bytes).unwrap();
}
