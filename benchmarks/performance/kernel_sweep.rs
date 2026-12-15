// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent_kernels::{cholesky::*, gram::*, numeric::*, portable, update_scatter};
use std::{hint::black_box, io::Write, time::Instant};
fn main() {
    let mut args = std::env::args().skip(1);
    let case = args.next().unwrap();
    let n: usize = args.next().unwrap().parse().unwrap();
    let mut file = std::fs::File::create(args.next().unwrap()).unwrap();
    let mut seed = 42u64;
    let mut data = |len| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 11) as f64 / 9007199254740992.0 - 0.5
            })
            .collect::<Vec<_>>()
    };
    let mut a = data(n * n);
    for i in 0..n {
        a[i * n + i] = n as f64;
    }
    let b = data(n);
    let d = data(n * 4096);
    let l = {
        let mut l = vec![0.; n * n];
        cholesky_spd_into(&a, n, &mut l).unwrap();
        l
    };
    let mut out = vec![0.; n * n];
    let mut y = vec![0.; n];
    let mut run = |out: &mut Vec<f64>| {
        match case.as_str() {
            "spd" => cholesky_spd_into(&a, n, out).unwrap(),
            "psd" => cholesky_psd_into(&a, n, 1e-12, out).unwrap(),
            "inv" => *out = chol_inverse(&l, n),
            "fwd" => forward_solve_into(&l, n, &b, out),
            "back" => back_solve_into(&l, n, &b, out),
            "gram" => *out = design_gram_cholesky(&d, 4096, n).unwrap(),
            "square" => *out = invert_square(&a, n).unwrap(),
            "solve" => *out = solve_square(&a, n, &b).unwrap(),
            "rank" => midranks_into(&a, out).unwrap(),
            "scatter" => {
                y.fill(0.);
                update_scatter(&mut y, out, 5, &b);
            }
            "pairs" => portable::pairwise_l1_fill(&b, out).unwrap(),
            _ => panic!(),
        }
        black_box(&out);
    };
    run(&mut out);
    for x in &out {
        file.write_all(&x.to_le_bytes()).unwrap();
    }
    let mut times = Vec::new();
    for _ in 0..7 {
        let t = Instant::now();
        let mut count = 0;
        while t.elapsed().as_millis() < 15 {
            run(&mut out);
            count += 1;
        }
        times.push(t.elapsed().as_nanos() / count);
    }
    times.sort();
    println!("{}", times[3]);
}
